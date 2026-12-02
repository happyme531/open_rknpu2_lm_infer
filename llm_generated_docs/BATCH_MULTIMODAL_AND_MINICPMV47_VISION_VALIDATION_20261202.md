# 连续批处理多模态与 MiniCPM-V 4.7 视觉验证

验证平台为 RK3588 主板和备用 1 号板。除特别注明外，使用 4 个 CPU 线程、CPU mask `0xf0` 和 NPU mask `7`。这里记录功能与数值对照。服务耗时使用测试当时的系统频率。

从「Attention 与 fused GELU」到「回归测试」记录 GELU 接入 tuned MM 之前的验证。该阶段结束时，主仓为 `18a3e0d`，native 为 `7454842`。重构后的结果另见本文末节。

## Attention 与 fused GELU

| # | 板端对照 | 最大绝对误差 | 条件 |
|---|---|---:|---|
| 1 | 双向 Attention，head dim 64 | 1.4298e-5 | 129 行、2 heads |
| 2 | 双向 Attention，head dim 72 | 1.6567e-5 | 129 行、2 heads、96 维物理步长，scale 按 72 维计算 |
| 3 | fused GEMM + bias + tanh GELU，1024×1152→4304 | 1.7679e-4 | FP16 输入与权重，和 CPU 双精度参考逐元素对照 |
| 4 | fused GEMM + bias + tanh GELU，256×4608→17216 | 1.7679e-4 | FP16 输入与权重，和 CPU 双精度参考逐元素对照 |
| 5 | 普通 FP16 GEMM，256×17216→1152 | 2.7313e-3 | 默认 K tile 4096，NPU Add tree，128 个 CPU 参考样本 |
| 6 | 普通 FP16 GEMM，256×4608→17216 | 6.1798e-4 | 默认 N tile 4096，128 个 CPU 参考样本 |

Attention 的 FP16 接口与 FP32 接口舍入到 FP16 的结果逐位一致。GELU 测试在同一个 workspace 中依次使用两套权重再切回首套权重，重复结果逐位一致。原有 core mask、尾部、补齐行与极值用例也通过。备用板上的两组高清投影 7264×1152→4304 和 1816×4608→17216 也完成了同样的逐元素与权重复用对照，最大绝对误差均为 1.7679e-4。12944 行的视觉 MLP 可在 4095 个 task 上限内完成规划。

大型 K 使用普通的 FP16 A 布局。宽输出使用单个 8 行 panel 的 task，直接指定输出 DMA 基址。融合 GEMM、bias、tanh GELU 均由 NPU 执行，保留原 FP32 carrier 布局。视觉编码器的 MiniCPM 2×2 窗口 softmax 和末端精确 erf GELU 使用 CPU。普通 FP16 GEMM 在 `K > 5120` 时默认使用 K tile 4096，在 `N > 8192` 时默认使用 N tile 4096。有效的调优缓存优先。

## Qwen3.5

C7 4B 使用同一 attention tile 256 比较单槽和 `--parallel 4`。图文请求返回 `From left to right, there is a solid red square followed by a solid blue circle.`，并发文本请求返回 `Paris`。单槽和批处理回答逐字一致。重复图文请求复用 512 个前缀 token，累计 `vision_ms` 保持不变。

纹理测试图使用单槽 tile 512、批处理 tile 128。并发端首次和缓存命中后的回答逐字一致，单槽和批处理分别在后半句生成不同描述。

Qwen3.5-35B-A3B 的官方 processor 配置在板端将同一张样图处理为 28×28 patch 网格、196 个视觉 token。对照测试验证 1152 隐层、16 heads 的投影形状，尚无该 MoE checkpoint 的整模图文推理记录。

## MiniCPM-V 4.7 输入

固定 Transformers 版本 `a3196ecf6ce04e8304f7a4c7f0605ae109d24571`。五组输入覆盖小图放大、1200×800 高清切片、1920×1080 与第二张图、相邻图片关闭 image ID，以及 `4x`。Rust 与 Pillow 参考的 FP32 patch 数据逐位一致。所有 token、patch 网格、Canvas M-RoPE 坐标、续写坐标和用户边界与参考一致。

复现入口为 `python scripts/minicpmv47/vision_reference.py golden tests/fixtures/minicpmv47/vision` 和 `cargo test --release --locked --test vision_input`。生成参考需要 PyTorch、Pillow、NumPy、tokenizers 和 safetensors。板端服务回归入口为 `tests/board/vision_batch.py`。

## MiniCPM-V 4.7 视觉前向

输入为发布样图 `samples/smoke_image.png`，448×448，1024 patches，64 个视觉 token。板端使用 FP16 视觉激活，PyTorch 参考将相同的 BF16 权重转为 FP32 计算。视觉权重所在 shard 的 SHA-256 与发布文件一致。配置和 safetensors 索引与发布 Git blob 一致。

| # | 阶段 | 余弦相似度 | 最大绝对误差 | 相对 L2 |
|---|---|---:|---:|---:|
| 1 | Patch embedding + position embedding | 0.999999963 | 0.0118103 | 0.0002735 |
| 2 | 第 6 层输出 | 0.999998737 | 0.0336757 | 0.00159836 |
| 3 | 窗口 merger | 0.999997876 | 0.0249634 | 0.00207125 |
| 4 | 第 26 层输出 | 0.999999205 | 2.90976 | 0.00126674 |
| 5 | Post LayerNorm | 0.999999913 | 0.0286655 | 0.00041763 |
| 6 | 最终视觉特征 | 0.999996844 | 0.0027113 | 0.00253746 |

设置 `OPEN_RKNPU2_TRACE_DIR` 后运行 `vision_probe` 抓取板端张量。使用 `vision_reference.py stages` 计算 PyTorch 参考，然后用 `vision_reference.py compare` 对照六处张量。探针重复编码命中一次视觉特征缓存。

备用 1 号板上的 1200×800 用例生成一个 thumbnail 和 2×3 切片，共 7264 patches、454 个视觉 token。完整编码和特征缓存复用均通过。对 PyTorch FP32 的六处抓点最低余弦相似度为 0.999994151，最终特征最大绝对误差为 0.00530779、相对 L2 为 0.00343701。阶段数据保存在 `results/vision-plan-mini-spare/wide-alignment.json`。

## MiniCPM-V 4.7 整模图文推理

主板以 `--expert-storage stream` 执行 `run --image` 并复现发布样图回答 `From left to right, there is a red square and a blue circle.`。输入为 95 token，生成 16 token，视觉 IOMMU 使用 1,151,528,960 B。

备用 1 号板用同一模型和流式专家缓存执行 1200×800 用例，得到相同的描述。输入为 498 token，生成 16 token，视觉 IOMMU 使用 1,305,579,520 B。fused GELU 的默认提交超时按 `M×N×K` 计算，限制在 500–30000 ms。

同一台备用板使用 attention tile 256 运行单槽、`--parallel 2` 和 `--parallel 4`。并发图文和文本请求复现单槽回答，分别为发布样图描述与 `Paris`。图文前缀总长为 515 token，两种并发配置的重复请求均复用 512 token。两轮中的编码器累计调用次数均为 1，重复请求的累计 `vision_ms` 逐值相等。

| # | 并发槽数 | 重复请求命中 token | 首次和重复请求后的累计 `vision_ms` | 视觉 IOMMU |
|---|---:|---:|---:|---:|
| 1 | 2 | 512 | 12889.165749 | 1,151,528,960 B |
| 2 | 4 | 512 | 12770.284151 | 1,151,528,960 B |

备用板有推理进程时共采集到 107 个内存样本，间隔 5 秒。最小 `MemAvailable` 为 25,723,020 KiB，进程 RSS 最大样本为 6,585,760 KiB。高清和服务验收均在备用板完成。主板此前在固定 500 ms 的高清提交超时后出现 IOMMU reset 错误，设备在该次验证结束时待恢复。

## 视觉调优

备用 1 号板对 448×448 发布样图运行 `tune --vision`，完成全部 13 个形状，报告包含两个窗口 merger 投影。空调优缓存下完成 13 次搜索，总耗时 1818.9 s。结果保存在 `results/vision-plan-tune/report.json`。

## 回归测试

`cargo test --release --locked` 在主板通过 234 项，另有 41 项显式标记为硬件或外部文件依赖。已分别运行 72 维 Attention 和新旧 fused GELU 的硬件用例。多模态批处理回归覆盖跨页哈希、恢复后解码坐标和抢占复用。全目标 Clippy 通过，`model-qwen35` 和 `model-minicpmv47` 分别通过 `--no-default-features` 全目标编译检查。

本地运行日志保存在 `logs/vision-plan-*.log`，阶段张量与服务原始响应保存在 `results/vision-plan-*`。

## GELU 接入 tuned MM 后的验证

融合 FP16 GEMM 在每个 `m_tile` 上完成全 K 计算，再加 FP32 bias、应用 tanh GELU LUT，最后收集为紧凑 FP16 或 FP32 输出。默认每次提交至多 128 行。策略筛选将 FP32 输出缓冲限制在 16 MiB，4095 个 task 上限和超时预算均按单次提交计算。视觉运行时按 K/N/activation 保留最近使用的两个逻辑 M，供 MiniCPM-V 窗口合并前后的层复用。

备用 1 号板上的 12944×1152→4304 和 1816×4608→17216 均完成完整输出和权重、bias 重绑定检查，最大绝对误差为 1.77e-4。宽投影 17216 通道的三核默认 `n_tile=5760` 已通过板测。调优回归还在 M=260、N=4304 上实际测量了 `m_tile=264`、`n_tile=4320` 的单块候选。

首次接入 tuned MM 后，备用 1 号板使用默认策略比较 Qwen3.5 C7 4B 样图、MiniCPM-V 448×448 样图及 1200×800 切片图。三组 FP16 视觉编码的最终特征与重构前逐位一致。这一组是视觉编码对照，整模图文与服务结果见上文。

同一阶段在 MiniCPM-V 448×448 上运行 `tune --vision`，复用了 10 条既有普通 MM 缓存，只搜索两个 `mlp_up` 形状和一个 `vit_merger_up` 形状，耗时 17.2 s。第二次运行命中全部 13 条策略，耗时 1.1 s。用这份缓存完成实际编码，最终特征相对默认策略的 L2 差异为 0.286%，这次对照同时更换了普通 MM 策略。17.2 s 的输入缓存已有普通 MM 记录，1818.9 s 的旧记录使用空缓存。

## 共享 MM workspace 与独立视觉塔

2026-12-03 在备用 1 号板验证 native `9535ae0` 的单阶段 GELU 搜索。MiniCPM-V 448×448 样图复用了 10 条普通 MM 记录，两个 `mlp_up` 和一个 `vit_merger_up` 分别以完整测量参数跑完 25、20、15 个候选。首次耗时 66.4 s，第二次 13 条全命中，耗时 1.1 s。

`vision_profile` 使用 FP16、默认策略、CPU mask `0xf0`、4 线程和 NPU mask `7`。Qwen3.5 C7 样图、MiniCPM-V 448×448 及 1200×800 切片图的完整特征均与该板重构前的输出逐位一致。MiniCPM-V 高清报告记录全部 7 个网格和 454 个视觉 token。448×448 的一次清空特征缓存后的采样为 2383.0 ms，其中 Attention 为 557.7 ms，窗口 merger 为 264.3 ms，最终 FP16 扩为 FP32 为 0.27 ms。

MiniCPM-V 以流式专家和同一张 448×448 图片执行图文预填充，再输入固定 token `[42, 185]`。新旧可执行文件的 token、位置、图像跨度及三行完整 FP32 logits 逐位一致。另一次 `run --image` 通过 `strace` 记录启动和首次编码，显式指定 `--ctx-size 2048` 时，checkpoint 的 `config.json` 与 `tokenizer.json` 各打开一次。
