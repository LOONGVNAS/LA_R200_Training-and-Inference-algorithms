# vLLM混淆概念

----

## 相关背景

----

```bash
vllm serve /home/Qwen3.8-27B \  
	--served-model-name Qwen3.8-27B \  
	--trust-remote-code \  
	--tensor_parallel_size 4 \  
	--port 8888 \  
	--gpu-memory-utilization 0.8 \  
	--max_num_seqs 32 \  
	--max_model_len 56000 \  
	--quantization sdaa_wint8 \  
	--enable-auto-tool-choice \  
	--tool-call-parser qwen3_coder \  
	--reasoning-parser qwen3 \  
	--enable-prefix-caching \  
	--compilation_config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \  
	--max_num_batched_tokens 8192
```

因为**“批大小”不是一个能直接设的参数**，而是由几个上限参数共同框定出来的**动态结果**。

------

### **一、核心概念对照表**

|      概念      |          对应参数          |     你的配置     |                           本质含义                           |
| :------------: | :------------------------: | :--------------: | :----------------------------------------------------------: |
| **上下文长度** |     `--max_model_len`      |      56000       |    **单条请求**的硬上限：输入 prompt + 输出 token 的总长     |
| **请求数上限** |      `--max_num_seqs`      |        32        | 单<mark>**轮**</mark>调度中最多同时进入 running 状态的**独立请求条数** |
| **Token 预算** | `--max_num_batched_tokens` |       8192       | 单轮 <mark>**forward**</mark> 中所有<span style="color:red">**请求**</span>的 **token 总数上限** |
| **实际批大小** |         无（动态）         | ≤32 且 ≤8192 tok |             上面两个约束取**交集**后的真实并发数             |
|   **并发数**   |         客户端行为         |    取决于压测    |              打到服务端的总请求量，超出部分排队              |

------

### **二、关键区别：请求数 ≠ 并发数**

这是最容易踩坑的地方。`--max_num_seqs 32` **不是全局并发上限**，而是"单批能塞多少条"。

```
客户端打进来 200 个请求
        ↓
vLLM 调度队列（全部接收，不拒绝）
        ↓
每轮只挑 ≤32 条送入 GPU running 状态
        ↓
剩余 168 条在 waiting 队列排队 → TTFT 升高
```

所以官方建议：**压测时 `max_num_seqs × data_parallel_size ≥ 实际总并发数`**，否则测出来的延迟数据里混入了大量排队时间，不反映真实推理性能![img](https://s2.zimgs.cn/ims?at=smstruct&kt=url&key=aHR0cDovL3MyLnppbWdzLmNuL2ltcz9hdD1zbXN0cnVjdCZrdD11cmwma2V5PWFIUjBjSE02THk5dGIyTnJMbkYxWVhKckxXbHRZV2RsTG1OdUwzTmtaVjl2ZG1WeWMyVmhjMTlvYjNOMFgyeHZaMjh2ZGpFdllXVmlNRE5qWWpVM00yWXlPV0poWWpoak1qVTRNV1psTlRneU1qaGtNREk9JnNpZ249eXg6aG5TX1ZWVXY4bUw2UEFvT2xTUFN3VVpBSG5jPSZ0dj0wXzAmcD0=&sign=yx:R-jDIdKH6Pf0vB--W1H_U0y9XPo=&tv=0_0&p=)。

------

### **三、两个限制的"与"逻辑关系**

`max_num_seqs` 和 `max_num_batched_tokens` 是**同时生效的与逻辑**——任意一个触顶，本轮就不再新增请求。

代入你的配置算一下：

|  场景  | 单请求长度  |              实际能跑几条              |  卡在哪个限制  |
| :----: | :---------: | :------------------------------------: | :------------: |
| 短对话 |  500 token  | 32 条（16000 tok？超限）→ 实际约 16 条 | **Token 预算** |
|  中等  | 2000 token  |                  4 条                  | **Token 预算** |
| 长文档 | 56000 token |            1 条（且需分块）            | **上下文长度** |

⚠️ **明显的配置失衡**：`max_num_seqs=32` 但 `max_num_batched_tokens=8192`，意味着平均每条请求只能分到 256 token。

只要 prompt 稍长，实际并发就远达不到 32，`max_num_seqs` 形同虚设。

------

### **四、Prefill 与 Decode 的分工**

这两个参数各自卡的是推理的不同阶段：

|          阶段           |                       特点                       |       主要受限参数       |
| :---------------------: | :----------------------------------------------: | :----------------------: |
| **Prefill**（处理输入） | 一次性算完整个 prompt，算力密集（compute-bound） | `max_num_batched_tokens` |
| **Decode**（逐字生成）  |    每步只出 1 token，带宽密集（memory-bound）    |      `max_num_seqs`      |

Decode 阶段 Tensor Core 大量空转，vLLM 会把 prefill 的 chunk **搭便车**塞进 decode 的空闲算力里，这就是 Chunked Prefill / SplitFuse 的精髓。

------

### **五、显存约束：真正的天花板**

参数设得再大，最终受显存制约。

KV Cache 占用公式：

```
KV Cache = 2 × 层数 × 头数 × 头维度 × 序列长度 × 精度字节数 × 并发数
```

简化估算：**KV Cache ≈ 参数量(B) × 序列长度 × 并发数 × 0.0013**（FP16）

 `--max_model_len 56000` 是个**很激进的值**。

它决定了 vLLM 预分配的 KV Cache 元数据规模——上下文开越大，同等显存下能容纳的并发数就越少。

------

### **六、针对你这条命令的调优建议**

```bash
vllm serve /home/Qwen3.8-27B \
  --tensor_parallel_size 4 \
  --gpu-memory-utilization 0.8 \
  --max_num_seqs 32 \          # ← 偏保守
  --max_model_len 56000 \      # ← 偏激进，吃显存
  --max_num_batched_tokens 8192  # ← 与 max_num_seqs 不匹配
```

**三个调整方向：**

1. **若业务不需要 56K 上下文** → 降到 16384 或 32768，能显著腾出显存给并发
2. **若追求吞吐** → `max_num_batched_tokens` 提到 16384~32768，官方建议小模型在大卡上 >8192![img](https://s2.zimgs.cn/ims?at=smstruct&kt=url&key=aHR0cDovL3MyLnppbWdzLmNuL2ltcz9hdD1zbXN0cnVjdCZrdD11cmwma2V5PWFIUjBjSE02THk5dGIyTnJMbkYxWVhKckxXbHRZV2RsTG1OdUwzTmtaVjl2ZG1WeWMyVmhjMTlvYjNOMFgyeHZaMjh2ZGpFdllXVmlNRE5qWWpVM00yWXlPV0poWWpoak1qVTRNV1psTlRneU1qaGtNREk9JnNpZ249eXg6aG5TX1ZWVXY4bUw2UEFvT2xTUFN3VVpBSG5jPSZ0dj0wXzAmcD0=&sign=yx:R-jDIdKH6Pf0vB--W1H_U0y9XPo=&tv=0_0&p=)
3. **若追求低延迟** → 保持 8192 甚至降到 2048，ITL（token 间延迟）更平稳![img](https://s2.zimgs.cn/ims?at=smstruct&kt=url&key=aHR0cDovL3MyLnppbWdzLmNuL2ltcz9hdD1zbXN0cnVjdCZrdD11cmwma2V5PWFIUjBjSE02THk5dGIyTnJMbkYxWVhKckxXbHRZV2RsTG1OdUwzTmtaVjl2ZG1WeWMyVmhjMTlvYjNOMFgyeHZaMjh2ZGpFdllXVmlNRE5qWWpVM00yWXlPV0poWWpoak1qVTRNV1psTlRneU1qaGtNREk9JnNpZ249eXg6aG5TX1ZWVXY4bUw2UEFvT2xTUFN3VVpBSG5jPSZ0dj0wXzAmcD0=&sign=yx:R-jDIdKH6Pf0vB--W1H_U0y9XPo=&tv=0_0&p=)vLLM D…

 `--enable-prefix-caching`，在多轮对话/RAG 场景下能复用相同前缀的 KV Cache，**相当于变相提高了有效并发**，这个开得很对。

------

### **一句话总结**

> **`max_model_len` 管"单条能多长"，`max_num_seqs` 管"单批能几条"，`max_num_batched_tokens` 管"单批总共多少 token"，三者取交集才是真实批大小；而显存（权重 + KV Cache）是所有参数的最终天花板。**



## 扩展内容 vLLM单轮

---

单轮”是一种通俗解释，它对应的正是 vLLM 源码里的 **Step（推理步 / 迭代）** 这个核心概念。

而“Forward”则是这个 Step 内部真正调用 GPU 进行计算的动作。

要彻底搞懂这组概念，我们需要把视角从“静态参数”切换到“动态时间轴”上。

------

### **一、什么是“单轮”（Step）？**

在 vLLM 的引擎层（EngineCore）中，有一个永不停歇的**主循环（Busy Loop）**。

这个循环每“跳动”一次，就是一个 **Step**（前面说的“单轮”）。

**一个 Step = 一次完整的调度决策 + 一次 GPU 前向计算 + 一次采样出字 + 一次状态回写**

这就是 vLLM 实现**连续批处理（Continuous Batching）**的物理基础。

它不像传统批处理那样“等一桌菜上齐了才开席”，而是像高速公路收费站——每过一个 Step，就有跑完的请求“下车”释放显存，同时有新请求“插队上车”。

------

### **二、一个 Step 内部发生了什么？（四个动作）**

结合 vLLM V1 引擎的源码逻辑，一个 Step 严格分为四个阶段：

```python
# EngineCore.step() 的核心逻辑（简化版）
def step(self):
    # ① 调度：决定这一轮 GPU 要为哪些请求、算多少 token
    scheduler_output = self.scheduler.schedule()
    
    # ② 执行：把排课表发给 GPU，触发 Forward 计算（非阻塞）
    self.executor.execute_model(scheduler_output, non_block=True)
    
    # ③ 采样：等 GPU 算完 logits，抽出下一个 token
    model_output = self.executor.sample_tokens(grammar_output)
    
    # ④ 回写：更新每个请求的进度，释放跑完请求的显存
    self.scheduler.update_from_output(scheduler_output, model_output)
```

------

### **三、什么是“Forward”？**

**Forward（前向传播）** 就是上面第②步 `execute_model` 中，真正让 GPU 的 Tensor Core 跑起来的动作。

在一个 Step 里，**GPU 只执行一次 Forward**。但这一次 Forward 计算的内容，是调度器精心拼凑出来的“大杂烩”：

|       请求类型       |     这一步 Forward 要算多少 Token      |          阶段           |
| :------------------: | :------------------------------------: | :---------------------: |
|  刚进来的长文档请求  | 比如 2048 个 token（被切块的 Prefill） | **Prefill（计算密集）** |
| 正在逐字生成的请求 A |               1 个 token               | **Decode（带宽密集）**  |
| 正在逐字生成的请求 B |               1 个 token               | **Decode（带宽密集）**  |

调度器把这些不同长度的 token **拼成一个扁平的一维张量**，一次性喂给模型。

这就是为什么 vLLM 能把 Prefill 和 Decode 混在一起跑，把 GPU 喂得饱饱的。

------

### **四、把“单轮”与前面的参数串起来**

现在，可以用“时间轴”的视角，重新理解你那条启动命令里的参数：

#### **1.** `--max_num_batched_tokens 8192` **=** ***\*单轮 Token 预算\****

这是**每一个 Step（单轮）**里，Forward 计算能处理的 token 总数上限。

- 若这一轮有 3 个请求在 Decode（消耗 3 个 token），那么剩下的 8189 个预算，就可以分给新进来的长请求做 Prefill。
- 若新请求有 56000 个 token（你的 `max_model_len`），它一步吃不完 8192，就会被**切块（Chunked Prefill）**，分 7 个 Step（单轮）才算完。

#### **2.** `--max_num_seqs 32` **=** ***\*单轮最大上车人数\****

这是**每一个 Step（单轮）**里，能同时参与 Forward 计算的**独立请求条数**上限。

- 哪怕 Token 预算还剩很多，只要 running 队列里已经有 32 个请求了，第 33 个请求就只能在 waiting 队列里等下一个 Step。

#### **3.** `--max_model_len 56000` **=** ***\*单条请求的总寿命\****

这不是单轮的限制，而是一条请求从生到死，累计能达到的最大长度（输入 + 输出）。

------

### **五、动态时间轴演示（核心！）**

假设你的配置：`max_num_seqs=32`，`max_num_batched_tokens=8192`。
现在同时来了 3 个请求：R1（prompt 5000 token）、R2（prompt 100 token）、R3（prompt 100 token）。

| Step（单轮） |                     调度器决策（排课表）                     |  消耗预算   |                    说明                    |
| :----------: | :----------------------------------------------------------: | :---------: | :----------------------------------------: |
|  **Step 1**  |    R1: 5000 (Prefill) R2: 100 (Prefill) R3: 100 (Prefill)    | 5200 / 8192 | 三个请求的 prompt 一步全算完，预算还剩很多 |
|  **Step 2**  |         R1: 1 (Decode) R2: 1 (Decode) R3: 1 (Decode)         |  3 / 8192   |    全部进入 Decode，每轮只出 1 个 token    |
|  **Step 3**  |         R1: 1 (Decode) R2: 1 (Decode) R3: 1 (Decode)         |  3 / 8192   |                继续 Decode                 |
|  **Step 4**  | R1: 1 (Decode) R2: 1 (Decode) R3: 1 (Decode) **R4: 3000 (Prefill)** | 3003 / 8192 |   R2 跑完下车了，新来的 R4 立刻插队上车    |

**关键洞察**：
在 Step 2 和 Step 3 时，预算只用了 3/8192，GPU 算力大量闲置（这就是之前 Roofline 模型中 Decode 阶段的 memory-bound 问题）。
这时候若有新请求进来，vLLM 会毫不犹豫地把它塞进这一轮的 Forward 里，**用 Prefill 的算力去填补 Decode 的空闲**。

------

### **六、一句话总结**

> **“单轮”（Step）是 vLLM 引擎跳动一次的时间片；“Forward”是这一轮里 GPU 真正干活的那一下。**
> **`max_num_batched_tokens` 规定了这一轮 Forward 最多能算多少 token，`max_num_seqs` 规定了最多能塞几个请求。它们共同决定了每一轮“拼车”的规模。**
