# vLLM  连续批处理

---

vLLM 里**连续批处理（Continuous Batching / Iteration-level Scheduling）是默认开启的调度行为，没有单独的 `--enable-continuous-batching` 开关**。

真正控制“每一轮怎么组批、能塞多少请求/token”的，是调度器（SchedulerConfig）相关参数；

## 直接相关：调度器核心参数

### 1. `--max-num-seqs`

- 含义：**单个调度 step 里同时处于 RUNNING 的序列（请求）数上限**。
- 连续批处理每轮重新组批时，running 队列最多就这么多条；新请求要等有槽位才插入。
- 调优：太低 GPU 饿着；太高 KV Cache 碎片化、抢占（preemption）暴涨。
- 约束：`max_num_batched_tokens >= max_num_seqs`（源码校验会报错）

### 2. `--max-num-batched-tokens`

- 含义：**单次前向（one scheduler step）最多处理的 token 总数**（prefill + decode 合计）。
- 这是 V1 调度器的**token budget**：先塞 decode，剩余预算再切 prefill。
- 调优：
  - 小（2048~4096）→ ITL 好，聊天场景
  - 大（8192~16384）→ TTFT 好，吞吐优先
  - 接近 `max_model_len` → 近似“整段 prefill”，接近 V0 行为
- 注意：它必须 ≥ `max_num_seqs`；若 < `max_model_len` 且没开 chunked prefill，启动可能崩

### 3. `--enable-chunked-prefill`

- 含义：把长 prompt 切成小块，和 decode 请求**混在同一批**里跑。
- 开启后调度策略从“prefill 优先”变为 **decode 优先**：先把 pending decode 全批进去，剩余 `max_num_batched_tokens` 预算再切 prefill。
- V1 里默认启用；它是“连续批处理能处理长 prompt 而不 stalls”的关键配合项

### 4. `--long-prefill-token-threshold`（V1）

- 含义：超过该长度的 prompt 才被当作“长请求”做分块限流；0=不限制。
- 作用：防止一个超长 prefill 把整批 token 预算吃光，饿死 decode

### 5. `--scheduler-delay-factor`（部分版本/场景）

- 含义：调度器在第一个请求到达后，**额外等待一小段时间**再规划批次，好让突发请求攒进同一批。
- 纯吞吐场景可上调（0.3~0.6）；低延迟场景设 0 或极小
- 注意：vLLM 核心 V1 里此参数行为随版本变化，以启动日志为准。

### 6. `--max-num-active-seqs`（V1 新参数）

- 含义：只限制“允许进入 RUNNING 的请求数”，**不缩小 model runner / CUDA graph 容量**（区别于 `max_num_seqs`）。
- 用途：想让 decode batch 更小、但不想重捕获 graph 时用；必须 ≤ `max_num_seqs`

## 二、间接相关：决定“批能不能真跑起来”的资源参数

这几个不叫批处理参数，但连续批处理的实际并发上限被它们卡死：

| 参数                         | 和连续批处理的关系                                           |
| ---------------------------- | ------------------------------------------------------------ |
| `--gpu-memory-utilization`   | 决定 KV Cache 可用显存 → 实际能并发多少条序列                |
| `--max-model-len`            | 单请求最大长度，影响 KV 预留；按业务下调可释放 KV 给更多并发 |
| `--kv-cache-dtype`（如 fp8） | 降低每条序列 KV 占用 → 同样显存下 batch 能更大               |
| `--enable-prefix-caching`    | 相同前缀不重复算 prefill，变相提升连续批处理下长 prompt 的吞吐 |

## 三、一个典型配置示例

```bash
vllm serve my-model \
  --max-num-seqs 256 \
  --max-num-batched-tokens 8192 \
  --enable-chunked-prefill \
  --gpu-memory-utilization 0.90 \
  --max-model-len 8192
```

调度逻辑：每 step 先跑完所有 pending decode（≤256 条），剩 8192−decode_tokens 的预算切 prefill；请求结束立刻出批，等待队列立刻补位 —— 这就是连续批处理。

## 四、避坑要点

- `max_num_batched_tokens >= max_num_seqs` 是硬约束，否则启动报错
- **长 prompt 场景卡的是 `max_num_batched_tokens`**，短 prompt 高并发卡的是 `max_num_seqs`
- KV Cache 打满时（`kv_cache_usage_perc` 常年 >95%、preempted 涨），**调小 `max_num_seqs` 反而吞吐上升**，因为减少了重算
- 连续批处理**没有开关**，别去找 `--enable-continuous-batching`；调的就是上面这组 scheduler 参数

**连续批处理看 `max_num_seqs`（条数）+ `max_num_batched_tokens`（token 预算）+ `enable_chunked_prefill`（长 prompt 混跑），其余是配套资源参数。**



# vLLM 推理引擎的变化

----

在 vLLM 语境里，**V0 / V1 不是模型版本号，也不是 0.x / 1.x 的 API 版本，而是 vLLM 推理引擎的两代核心架构（Engine Core）代际**。

## 一、分别是什么

### V0（旧引擎）

- 2023 年 vLLM 开源初期的原始架构，代码在 `vllm/engine/` + `vllm/core/scheduler.py`
- 调度器与 GPU Worker 同进程，用 **waiting / running / swapped 三队列状态机**管理请求
- 未开 chunked prefill 时，**一个 step 要么全 prefill、要么全 decode**，不能混批
- 高并发下 Python 调度、SequenceGroup 生命周期维护成为 CPU 瓶颈

### V1（新引擎）

- 2025-01-27 发布 alpha，之后逐步设为默认；**V0 现已完全废弃**（RFC #18571）
- 代码在 `vllm/v1/`，主路径 `vllm/v1/core/sched/scheduler.py`
- 进程拓扑重构：**API Server（分词/多模态预处理/反分词/SSE）与 EngineCore（调度+执行）拆成两个进程，ZMQ 异步通信**
- 调度器扁平化：取消 swapped 队列，把请求统一看成 **“待处理 token 流”**，每步只按 **`max_num_batched_tokens` 这一个 token budget** 分配——`{req_id: num_tokens}` 字典
- **天然支持 prefill/decode 混批**（chunked prefill 默认开），先满足 running 的 decode，剩余预算切给 waiting 的 prefill

## 二、对照上一轮参数，关键差异就在这

| 维度                     | V0                   | V1                                              |
| ------------------------ | -------------------- | ----------------------------------------------- |
| 调度单位                 | SequenceGroup / 阶段 | 统一 token 预算                                 |
| prefill 与 decode        | 同 step 二选一       | **可同批混跑**                                  |
| chunked prefill          | 条件性开启           | **默认启用**                                    |
| `max_num_batched_tokens` | 偏 prefill 批次上限  | **整个 step 的总 token 预算**                   |
| CUDA Graph               | 较少                 | 捕获占显存更多，但 Piecewise Graph 让混批也能用 |
| 性能                     | 基线                 | 吞吐最高 +1.7x（同内核，纯靠 CPU 开销降低）     |

所以上一轮说的“**接近 `max_model_len` 时近似 V0 的整段 prefill 行为**”，就是指：V1 里把 `max_num_batched_tokens` 调得很大，prefill 不再被切块，表现退回 V0 那种“一个长 prompt 独占一次前向”的模式。

## 三、和版本号的关系（容易混）

- **V0 / V1 = 引擎架构代际**（`vllm/v1/` 目录是否存在）
- **0.6 / 0.8 / 1.x = pip 包版本号**
- 大致时间线：vLLM **0.6.x** 开始引入 V1 引擎（实验性），**0.8.x** 起 V1 成为默认，**后续版本 V0 被完全移除**
- 现在新部署基本都是 V1；`vllm/engine/` 只留兼容层

> 判断自己在跑哪代：看启动日志有无 `EngineCore` / `V1` 字样，或直接看源码路径是 `vllm/v1/core/sched/scheduler.py`（V1）还是 `vllm/core/scheduler.py`（V0）。

**V0 是“三队列分相调度”的旧引擎，V1 是“统一 token 预算 + 前后端拆进程 + prefill/decode 混批”的新引擎；**

**上一轮调的那些 scheduler 参数，语义是按 V1 讲的。**

