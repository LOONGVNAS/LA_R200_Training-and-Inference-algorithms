# vLLM推理框架并发请求

----

## max_num_seqs 参数

`max_num_seqs` 决定的是**调度层面的“同时运行序列数上限”**，是硬上限；

但实际能稳住的并发，是 `min(调度并发, KV Cache 显存并发)`，还受 `max_num_batched_tokens`、前端连接数等影响。

## `max_num_seqs` 含义

- 含义：一个调度 step 里最多有多少条序列（请求）处于 RUNNING，超过就进 waiting 队列排队
- 默认 256；它**不限制“客户端同时发多少请求”**，只限制“引擎同时算多少条”

> 客户端发 1000 个请求，`max_num_seqs=256` → 256 条在跑，744 条在队列里等，不是报错。

## 实际并发的三个天花板

### 1. 调度上限：`max_num_seqs`

硬上限，但**给太大没用**，甚至有害（见下文抢占）。

### 2. 显存上限：KV Cache 容量

KV Cache 由 `--gpu-memory-utilization` 预分配，每条序列按长度占用，这个上限是物理的 ：

```
显存并发 ≈ KV Cache 总 token 数 / 平均每请求 token 数
```

例：KV pool 350K tokens，平均请求 2000 tokens（入 1500 + 出 500）→ **显存并发 ≈ 175**

- `max_num_seqs=128` → 实际卡在 128，显存有富余
- `max_num_seqs=512` → 显存先撑不住，**频繁抢占（preempt）重算**，吞吐反而掉

### 3. Token 预算：`max_num_batched_tokens`

一个 step 最多处理多少 token。

短 prompt 高并发时，`max_num_seqs` 是主要瓶颈；

长 prompt 场景，卡的是 `max_num_batched_tokens` 。

启动时还要求 `max_num_batched_tokens(常使用8192的调优) >= max_num_seqs`。

## 三、“并发”三种口径别混

| 口径                    | 由什么决定                                       |
| ----------------------- | ------------------------------------------------ |
| 客户端在途请求数        | 压测工具并发度、uvicorn worker／连接队列         |
| 引擎 RUNNING 数         | `max_num_seqs` + KV 显存 + token 预算            |
| 单 step 实际 batch size | 调度器按 token budget 动态组批，≤ `max_num_seqs` |

日常说“vLLM 并发”通常指第二种。

## 四、怎么判断是哪一个在卡

看日志和指标：

- `vllm:num_requests_running` 贴着 `max_num_seqs` 不动
- `vllm:num_requests_waiting` 一直堆
- `vllm:kv_cache_usage_perc` 常年 >95%
- 日志里 `preempted` 计数在涨

四条同时成立 = **KV 不够、`max_num_seqs` 给大了**，往下压到 48/64 吞吐反而升 。

经验做法：**先用 KV cache 算出的显存并发当天花板，再取 60%~70% 作为 `max_num_seqs` 起点**，用抢占次数校准 。

------

**`max_num_seqs` 是“调度闸门”，不是“并发总量”；真实并发 = min(闸门, KV 显存能装下的条数, token 预算允许的数)。**



# 太初加速卡的情况

----

两卡共 128GB（通常指 2×64GB）、`gpu-memory-utilization=0.8`，**不能直接套固定值**：

先看是 TP=2 还是两实例，再按模型权重、KV Cache、业务长度反推 `max_num_seqs`，`max_num_batched_tokens` 按 prefill/decode 场景定。

## 先算可用的显存

- 128GB × 0.8 = **102.4GB**（TP=2 时是每卡 64GB×0.8=51.2GB，合计仍是 102.4GB；两实例则各自 51.2GB，不能混算）
- 这 102.4GB 里还要放**模型权重 + 激活/临时缓冲 + CUDA Graph**，剩下的才是 KV Cache

启动日志会打印 `Maximum concurrency`（按 `max_model_len` 算的并发上限），**以这个为准**，比手算准。

> [!NOTE]
>
> 例：70B BF16 权重约 140GB，两卡 128GB 装不下（即使不开 0.8 也不够）→ 需 W4A16（~35GB）或 FP8（~70GB）等才能放下；7B/14B/32B 则余量充足
>
> 70B INT8是否能放得下，详见后面的扩展

## max_num_seqs：按 KV 并发天花板取

```
显存并发 ≈ KV Cache 总 token 数 / 平均每请求 token 数
max_num_seqs ≈ 显存并发 × 0.6~0.7
```

举例（8B 级 GQA 模型，BF16 每 token KV 约 128KB）：

- 假设权重后 KV 池剩 ~80GB → 约 655K tokens
- 平均请求 2000 token（入 1500 + 出 500）→ 显存并发 ≈ 327
- `max_num_seqs` 取 **192~224**

不同场景起点：

- 短对话/分类（avg <1K）：**128~256**
- 通用 RAG/摘要（avg 2-4 K）：**64~128**
- 长文档（avg 8K+）：**32~64**
- 大 MoE（DeepSeek 类）：**4~16**

> 给太大不会提升并发，只会触发抢占重算，吞吐反而掉。

## max_num_batched_tokens：按延迟偏好定

- 聊天/低 ITL：**4096~8192**
- 吞吐优先/长 prompt：**8192~16384**
- 硬约束：`max_num_batched_tokens >= max_num_seqs`
- 开 `--enable-chunked-prefill`（V1 默认开），长 prompt 切块与 decode 混跑

## 一组可直接用的起点

```bash
vllm serve YOUR_MODEL \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.8 \
  --max-model-len 8192 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 8192 \
  --enable-chunked-prefill \
  --enable-prefix-caching
```

> ⚠️ 以上 `max_num_seqs=128` 只是**保守起点**，不是 128GB 的必然答案。
>
> 若日志显示 `Maximum concurrency for 8192 tokens per request: 640.00`，可上调到 256~384；
>
> 若首轮压测 `kv_cache_usage_perc` 常年 >95% 且 preempted 增长，则下调。

## 调优 SOP

1. 先用上面保守配置启动，记下日志 `Maximum concurrency`
2. `max_num_seqs` 从 `天花板×0.65` 起，逐步上调压测
3. 盯三个指标：`num_requests_running` 是否贴顶、`kv_cache_usage_perc` 是否 >95%、`preempted` 是否增长
4. 出现抢占 → 降 `max_num_seqs` 或降 `max_model_len`；GPU 闲 → 升 `max_num_batched_tokens`

不要一上来就拉满 `max_num_seqs`；抢占重算会直接吃掉吞吐收益。

