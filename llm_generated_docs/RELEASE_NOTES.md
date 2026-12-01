# v0.13.0

- OpenAI 兼容服务新增基于共享分页 KV 池的连续批处理（`serve --parallel N` / `-np N`），将多路文本请求的 decode 与分块 prefill 合并到同一个模型步，支持 Qwen3、Llama、Granite 和 Qwen3.5 系列文本请求。
- 支持跨请求完整页前缀缓存复用与紧池抢占重算：共享 KV 池容量默认为 `ctx-size × parallel` 向上对齐到整页，可通过 `--kv-pool-tokens` 与 `--attention-tile`（默认 128，支持 128/256/512）调整；容量紧张时按 LIFO 抢占并重放历史，准入阶段结合活跃请求与待入槽请求的完整已知输入避免抖动。单条请求生成达到池剩余容量时以 `finish_reason="length"` 正常结束。
- Qwen3.5 并发模式新增按需分配的循环状态检查点池，复用 `--ctx-checkpoints` 参数（并发默认 8 槽，`0` 关闭检查点与跨请求 KV 复用），支持共享分叉点自动识别、多轮 decode 跨页边界捕获以及独占零拷贝恢复。
- `/health` 新增 `batch`（含抢占次数、重算行数与延迟准入计数）、`batch_prefix`（含逻辑 KV 块与 `ssm_pool` 懒分配槽数/字节数）与 `kv_pools`（逐 IOMMU 域物理页分配）；服务按墙钟窗口报告 prefill/decode 吞吐、缓存命中、运行槽位及投机解码统计。
- 底层算子库 `rknpu2_matmul_open` 新增单页不可变 KV 封页与多页挂接接口，并合入吸收态单行 MLA decode 单核执行优化（Ling-3.0-tiny 长上下文 decode 提速约 5.8%）。
- 发布 ARM64 Docker 镜像至 GHCR，镜像标签为 `0.13.0` 和 `latest`。
- RK3588 上验证了 Qwen3-4B、Qwen3.5-4B（CPU/TF32 GDN）与 Ling-3.0-tiny 的全词表 logits 一致性，以及 Dense 与 Qwen3.5 的并发前缀分叉、多轮续聊、高压抢占和 IOVA/RSS 稳定性。
