# Qwen3.5-4B 与 MoE（35B-A3B / 15B-A2.5B）性能剖析与优化计划（2026-12-20）

基于当前仓库（runtime `7f33fd9`、native `9a03d49` 基准工作树）的既有 RK3588 板端实测报告、Perfetto/NoC 原始样本及源码，统一梳理 **Qwen3.5-4B C7**、**MiniCPM-V 4.7 35B-A3B（`qwen3_5_moe_text`）** 与 **MiniCPM5-15B-A2.5B（`minicpm5_moe`）** 的当前性能水位、P/D 算子瓶颈及跨模型优化计划。

硬件测试基准：RK3588（CPU4–7 @ 2.4 GHz、NPU×3 @ 1.0 GHz、DDR @ 2.112 GHz）。三核理论峰值：W4A8 逻辑 / INT8 **6.144 TOPS**，FP16 **3.072 TOPS**，TF32 **1.536 TOPS**，DDR 总线 **33.792 GB/s**。

---

## 第一部分：Qwen3.5-4B（Dense 混合架构）

模型配置：32 层 = **24 层 GDN + 8 层 GQA**，`H=2560`、`F=9216`、`vocab=248,320`；C7 混合量化（197 W4 + 52 W8，29/32 层 FFN down 为 W4，W8 LM head 逻辑权重 635.7 MB）。

### 1.1 当前性能水位

| 序号 | 场景 | 实测吞吐 (tok/s) | 有效算力 / 占比 | NPU / 系统 DDR (GB/s) | 峰值 RSS (GiB) | 来源 |
|---:|---|---:|---:|---:|---:|---|
| 1 | pp512（单 ubatch128，无 MTP，11/18 基线） | 159.77（3204.7 ms） | 1.167 T / 19.9% | 7.03 / 15.31（45.3%） | ~3.7 | [HYBRID_LLM_OPERATOR_PROFILE_OPENMP_026BF56.md](HYBRID_LLM_OPERATOR_PROFILE_OPENMP_026BF56.md) |
| 2 | pp512（单 ubatch128，叠加门控并行 + GDN 四行准备） | 174.60（2932.4 ms） | — | — | ~3.7 | [QWEN35_GDN_PREFILL_STAGES_20261119.md](QWEN35_GDN_PREFILL_STAGES_20261119.md) |
| 3 | pp512 / pp1024 / pp3800（双 ubatch，含 head） | 178.53 / 179.16 / 171.25 | — | — | 4.59（workspace 复用后 4.17） | [README_zh.md](../README_zh.md)、[PREFILL_WORKSPACE_V1_20261120.md](PREFILL_WORKSPACE_V1_20261120.md) |
| 4 | decode128 @512（无 MTP，AR） | 9.56（104.6 ms/tok） | 0.080 T / 1.3% | 22.07 / 23.94（70.9%） | ~3.7 | [HYBRID_LLM_OPERATOR_PROFILE_OPENMP_026BF56.md](HYBRID_LLM_OPERATOR_PROFILE_OPENMP_026BF56.md) |
| 5 | decode128 @512 / @1024 / @3800（MTP1） | 11.45 / 11.41 / 10.66 | — | — | 3.82 | [README_zh.md](../README_zh.md) |
| 6 | 长上下文 4K / 8K / 16K / 32K / 64K（无 MTP） | P: 158.3 → 82.0<br>D: 9.21 → 4.42 | — | — | 3.69 → 6.49 | [QWEN35_LONG_CONTEXT_20261027.md](QWEN35_LONG_CONTEXT_20261027.md) |

整体特征：
- **Prefill 受限于 CPU 处理、无谓拷贝与同步空档**：有效算力仅 **19.9%**，系统 DDR 仅 **45.3%**，NPU 与 DDR 均远未打满。
- **Decode 强内存带宽受限**：有效算力仅 **1.3%**，系统 DDR 均值 **70.9%**，W8 LM head 已达 **91.9%**（31.05 GB/s）。普通 M=1 AR 单步读权重总量 **2.476 GB/token**，即使全程跑满 30.3 GB/s，纯权重搬运底线也有 **81.7 ms/token（~12.2 tok/s）**。

### 1.2 Prefill (P) 算子分解与源码级瓶颈

基线取自 11/18 实测（[samples.json](evidence/hybrid_profile_openmp_026bf56/qwen35/samples.json)），末列叠加 11/18 门控并行（−114 ms）与 11/19 GDN 四行准备（−58 ms）估算当前水位（总计 ~2932 ms）：

| 序号 | 算子组（pp512，ubatch128） | 11/18 实测 ms（占比） | 有效 TOPS / 算力占比 | NPU / 系统 DDR (GB/s) | 当前估算 ms（占比） |
|---:|---|---:|---:|---:|---:|
| 1 | FFN gate/up + SwiGLU（32×W4） | 835.9（26.2%） | 1.850 / 30.1% | 9.45 / 15.05（44.5%） | ~836（28.5%） |
| 2 | GDN mixer（24 层，NPU TF32 + CPU） | 751.2（23.5%） | 0.069 / 4.5% | 5.85 / 15.18（44.9%） | 688.6（23.5%） |
| 3 | GDN 前后投影（W4 12288 + W8 64 + W4 2560） | 624.1（19.6%） | 1.658 / 27.0% | 8.13 / 18.74（55.5%） | ~624（21.3%） |
| 4 | FFN down（29×W4 + 3×W8） | 333.6（10.5%） | 2.317 / 37.7% | 9.90 / 19.68（58.2%） | ~334（11.4%） |
| 5 | GQA 前后投影（8×W4） | 162.8（5.1%） | 1.846 / 30.1% | 9.58 / 19.35（57.3%） | ~163（5.6%） |
| 6 | 层 Norm、残差及 embedding | 150.6（4.7%） | — | 0.00 / 8.57（25.4%） | ~151（5.1%） |
| 7 | GQA Norm / RoPE / 输出门控 | 229.5（7.2%） | — | 0.00 / 4.59（13.6%） | ~115（3.9%） |
| 8 | GQA 核心（8 层，含 KV 更新） | 100.2（3.1%） | 0.172 / 5.6% | 3.33 / 12.13（35.9%） | ~100（3.4%） |

源码级关键发现：
1. **纯 CPU 算子并/向量化缺口（~266 ms / 9.0%）**：
   - `src/model/qwen35/decoder.rs`（L204–237）与 `src/model/qwen35/decoder/mixers.rs`（L120–135）调用单线程标量 `src/ops/norm.rs::rms_norm`（而 `src/model/cpu.rs::norm` 已有 NEON + 4 线程实现，加载期预加 `1.0 + w` 即可复用）；`decoder.rs` 把 residual `cpu.add` 与 `rms_norm` 分两次遍历 `hidden`；Q/K Norm 还先写 `w.norm_temp` 再 `copy_from_slice` 拷回。
   - `src/ops/activation.rs::sigmoid_gate`（L25–31）虽已按行 Rayon 并行（仍占 42.6 ms），但内部仍是标量 `exp()`，未复用同文件 L83 的 NEON `exp()`。
   - `src/model/qwen35/decoder/mixers.rs`（L108–149）的 `split_query_gate` 与 `src/ops/rope.rs::MRope::apply`（L124–148）全程单线程、无 cos/sin 缓存，且对 Q 和 K 重复算两遍 `sin_cos()`。
2. **GDN 输入投影 1.15 GiB 单线程 scatter 拷贝 + 极小 W8 提交（624 ms / 21.3%）**：
   - `in_proj_qkv + in_proj_z`（12288 列 W4）与 `in_proj_a + in_proj_b`（64 列 W8）在 `src/model/projection.rs::Projection::load` 被拆为 2 个 part。Prefill 时 `Projection::run_from`（L316–328）先把 `128×12288`（6 MiB）写进 `w.scatter`，再单线程逐行 `copy_from_slice` 拷到跨步 12352 的 `w.mixed`（pp512 96 次共 **1.15 GiB** 拷贝，实测 `q35.gdn_projection` 的 CPU 侧 `dsu_bytes` 为 6.71 GB，高于 NPU 侧的 5.39 GB）。
   - 同层 160 KiB 的 `w8.run 128x2560x64` 走 96 次独立 NPU 提交。拆分连续缓冲并把 `2560×64` W8 迁至 CPU NEON SDOT（可与 NPU `128×2560×12288` 重叠）可同时消除拷贝与小提交。
3. **GDN mixer prefill（688.6 ms / 23.5%：NPU 硬件仅 180.5 ms，其余 508 ms 为 CPU/状态往返/同步）**：
   - ubatch 间状态往返占 **82.05 ms**（导入 34.21 + 上传 12.78 + 下载 3.95 + 导出 31.11 ms，见 [QWEN35_GDN_PREFILL_STAGES_20261119.md](QWEN35_GDN_PREFILL_STAGES_20261119.md)）。每层 NPU 侧驻留 native 状态（24 层共 48 MiB GEM）仅在切 decode/checkpoint 时导出，pp512 可省 ~62 ms，pp4096 可省 ~635 ms。
   - `native/rk_npu_matmul/src/rk_npu_gdn_prefill.cpp`（L409–455）的 `for (int block = 0; block < blocks; ++block)` 完全串行，无 CPU/NPU 异步重叠；`coefficients(block 1)` 可与 `block 0` 的 `predict/update` 重叠，`collect(block 0)` 可与 `block 1` 的 `predict` 重叠，预计隐藏 ~45–90 ms。
   - 外层 `gdn_gates`（16.8 ms）仍为单线程标量 `softplus`/`sigmoid`；`gated_norm_parallel_strided`（57.1 ms）平方和归约仍为标量循环。
4. **W4A8 Linear / FFN 遗留与调度优化（FFN 占 39.9%，全 W4 Linear 占 ~66%）**：
   - **`rk_npu_w4a8_run_ffn_f32` 已合入 native（`6df8ec8`）但 Rust 未接**：2026-10-23 runtime `3b9ab0d` 仅接了 `run_swiglu_f32`（[DENSE_SWIGLU_INTEGRATION_20261023.md](DENSE_SWIGLU_INTEGRATION_20261023.md)），遗留了 SwiGLU 寄存器累计 maxabs + Down 复用 scale 入口（M128 单算子 FFN 额外降 2.25%，见 [DENSE_SWIGLU_SMALL_M_20261023.md](DENSE_SWIGLU_SMALL_M_20261023.md)）。Qwen3.5 同层 `gate_up`/`down` 共用同一 domain，29/32 层 W4 `down` 直接可用。
   - `native/rk_npu_matmul/src/rk_npu_w4a8_output.cpp`（L133–135）非最终波 `reduce_tiles<Final=false>` 仍按 `tiles.size()` 粗粒度分工不均；`rk_npu_i4_executor.cpp`（L100–111）多波流水串行做 `pack(w+1) → sync(w-1) → reduce(w-1)`，尚未将大块 partial 的 `FROM_DEVICE` 同步与 CPU 消费流水化（Down 同步重叠单算子已验证 −2.83%，见 [QWEN3_FFN_DOWN_BOTTLENECK_20261020.md](QWEN3_FFN_DOWN_BOTTLENECK_20261020.md)）。
   - W4A8 tuner 目前按 `run_f32` 而非融合 `run_swiglu_f32`/`run_ffn_f32` 选分块。

### 1.3 Decode (D) 算子分解与关键瓶颈

下表来自 11/18 实测（decode128 @512，无 MTP AR，总计 13386.9 ms = 104.6 ms/token）：

| 序号 | 算子组（decode128 @512，AR） | 耗时 ms（占比） | 每 token ms | NPU GB/s | 系统 DDR GB/s（占比） | 瓶颈性质 |
|---:|---|---:|---:|---:|---:|---|
| 1 | FFN gate/up + SwiGLU（32×W4） | 3535.2（26.0%） | 27.6 | 27.15 | 28.22（83.5%） | 接近带宽上限，靠投机/批处理摊薄 |
| 2 | GDN 前后投影（W4 + 极小 W8 64） | 2815.0（20.7%） | 22.0 | 22.62 | 23.82（70.5%） | 3072 次极小 W8 `1×2560×64` 提交拉低带宽 |
| 3 | LM head + 最终 Norm（W8, 248K 词表） | 2693.8（19.8%） | 21.0 | 30.31 | 31.05（91.9%） | 已触 DDR 物理极限（637.6 MB/tok） |
| 4 | FFN down（29×W4 + 3×W8） | 2090.9（15.4%） | 16.3 | 24.78 | 25.68（76.0%） | 中小矩阵提交/IRQ 占比高 + 3 层 W8 |
| 5 | GDN mixer（24 层，CPU FP32） | 1012.4（7.4%） | 7.9 | 0.00 | 12.18（36.0%） | 96.3 MB/tok 读写受限 CPU DSU 与跨池同步 |
| 6 | GQA 前后投影（8×W4） | 738.6（5.4%） | 5.8 | 24.75 | 25.87（76.5%） | 中小矩阵提交/IRQ 开销 |
| 7 | GQA 核心（8 层，含 KV 更新） | 395.8（2.9%） | 3.1 | 6.70 | 9.66（28.6%） | 短上下文小项；64K 下膨胀至 >50% |
| 8 | 其余开销 + Norm / RoPE / Gate | 325.4（2.4%） | 2.5 | 0.00 | — | 零碎 CPU 与调度 |

核心优化方向：
- **投机解码深化（最大杠杆，+30%~100%+）**：MTP1 受限单步提议及共享 636 MB W8 head，仅提速 +20%。DFlash 在 thinking 下接受长度达 3.3–5.7 token/轮（[QWEN35_DFLASH.md](QWEN35_DFLASH.md)），但尚未适配旋转 C7 且滑窗限 4K；verify 路径每轮还需整块拷贝 48 MiB GDN state。
- **LM head 减比特（21.0 ms/token）**：W8 已饱和 91.9% DDR，探索 W4A8 或高频 W8/低频 W4 混合量化（需 PPL 验收），单步省 ~318 MB（AR +11%，MTP 收益更大）。
- **GDN decode（7.9 ms/token，仅 36% DDR）**：软件清理包括 `gated_norm_parallel_strided` 补 `if rows <= 1` 串行快路径消除 OpenMP↔Rayon 跨池切换、`state.rs::prepare` 原地更新不重复 clone 96 KiB conv 历史、`mixer.rs` M=1 避免拷贝拆分连续 `convolved`；结构性优化可评估 BF16/FP16 state 存储（流量减半）或 NPU 更新驻留态。
- **极小 W8 `1×2560×64` 迁 CPU + NPU IRQ 绑核**：消除 3072 次极小 NPU 提交并与同层 W4 重叠（+1.2%–1.9%）；NPU IRQ42/43/44 绑 CPU4 在 Qwen3 上已验证整模 decode +2.33%（[IRQ_W8A8_TP_EVAL_20261102.md](IRQ_W8A8_TP_EVAL_20261102.md)）。
- **长上下文（16K–64K）INT8 KV Cache**：64K 较 4K 每 token 多 117.6 ms，几乎全部来自读取 2.0 GiB/token FP16 KV；NPU 直接消费 INT8 KV 预计 64K decode 提速 +25%–30%、RSS −2 GiB，并补齐 8K–64K 调优缓存消除 60,066 次 fallback。

---

## 第二部分：MoE 模型（MiniCPM-V 4.7 35B-A3B 与 MiniCPM5-15B-A2.5B）

两款模型配置：
- **MiniCPM-V 4.7 35B-A3B（`qwen3_5_moe_text`，与 Qwen3.5-35B-A3B 共用加载与执行路径）**：40 层 = **30 GDN + 10 GQA**，`H=2048`；GDN `16/32/128/128/K4`（与 Qwen3.5-4B 同形），GQA `Hq16/Hkv2/D256`（带输出门控）；256 路由专家 **top-8**（`F=512`，全 W4A8），共享 FFN（`F=512`，W8A8，带 `shared_expert_gate`），`vocab=248,144`（W8 LM head）；专家库 16.36 GB。
- **MiniCPM5-15B-A2.5B（`minicpm5_moe`）**：28 层 = **全 GQA**（无 GDN），`H=2048`，GQA `Hq32/Hkv2/D128`（**全 28 层带输出门控**）；第 0 层 Dense FFN（`F=8192`），第 1–27 层 160 路由专家 **top-16**（`F=512`，全 W4A8），共享 FFN（`F=512`，无 `shared_expert_gate`），`vocab=130,560`（W8 LM head）；专家库 6.90 GB。

注：仓库目前尚未单独对 Qwen3.5-35B-A3B checkpoint 跑完整基准，其文本骨干分析直接复用 MiniCPM-V 4.7 35B-A3B。

### 2.1 已有端到端性能汇总

| 序号 | 模型与配置 | 专家存储与设备 | 输入 / 生成 | Prefill (tok/s) | Decode (tok/s) | 峰值 RSS (GiB) | 数据来源 |
|---:|---|---|---|---:|---:|---:|---|
| 1 | **35B-A3B**，无投机，no-tune，12/13 最新版 C | 常驻（32 GB Firefly） | pp512 / tg64 | 75.50 | 8.67 | 17.78 | [MOE_DISPATCH_AND_IOVA_20261213.md](MOE_DISPATCH_AND_IOVA_20261213.md) |
| 2 | **35B-A3B**，无投机，no-tune，12/13 最新版 C | 万兆 NFS 流式（20 槽） | pp512 / tg64 | 27.01 | 2.51 | 3.73 | 同上 |
| 3 | **35B-A3B** + **DSpark 3**（10/29 Arena-Hard） | 常驻（32 GB Firefly） | 498 / 2110 → 128 | 59.00 / 63.06 | 8.41 / 9.31 | 19.67 / 20.12 | [MINICPMV47_DSPARK_REBENCH_20261029.md](MINICPMV47_DSPARK_REBENCH_20261029.md) |
| 4 | **35B-A3B** + **DSpark 3**（10/29 Arena-Hard） | 本地 NVMe 流式（8 GB H88K，20 槽） | 498 / 2110 → 128 | 33.98 / 44.44 | 4.92 / 5.74 | 5.46 / 5.88 | 同上 |
| 5 | **35B-A3B** + **DSpark 3 + 专家跳过 0.10**（有损） | 本地 NVMe 流式（8 GB H88K，20 槽） | 498 / 2110 → 128 | 41.19 / 54.78 | 7.89 / 8.03 | 5.34 / 5.69 | 同上（WikiText 40 槽达 10.22 tok/s） |
| 6 | **15B-A2.5B**，无投机，已调优，12/13 最新版 C | 常驻（32 GB Firefly） | pp256 / tg32 | 107.51（较旧版 +16.7%） | 11.69（较旧版 +6.9%） | 8.19 | [MOE_DISPATCH_AND_IOVA_20261213.md](MOE_DISPATCH_AND_IOVA_20261213.md) |
| 7 | **15B-A2.5B** + **DSpark 3**（12/05 旧版 K512/双 top-8） | 常驻（32 GB Firefly） | 512 / 4096 → 128 | 82.18 / 74.25 | 15.51 / 11.35 | 9.71 / 9.92 | [README_zh.md](../README_zh.md) |
| 8 | **15B-A2.5B** + **DSpark 3**（12/05 旧版，完整 top-16） | 本地 NVMe 流式（8 GB H88K，16 槽） | 512 / 4096 → 128 | 41.98 / 49.43 | 4.94 / 4.67 | 4.70 / 4.95 | 同上 |

### 2.2 常驻与流式分阶段耗时

#### 常驻模式（12/13 最新版 C 原始 JSON）

数据取自 [phase8.C8.resident.1.json](evidence/moe_dispatch_20261213/phase8.C8.resident.1.json)（35B-A3B）与 [C8.m15.1.json](evidence/moe_dispatch_20261213/C8.m15.1.json)（15B-A2.5B）：

| 序号 | 阶段分项 | 35B-A3B Prefill512 (ms / 占比) | 35B-A3B Decode64 (ms / 占比) | 15B-A2.5B Prefill256 (ms / 占比) | 15B-A2.5B Decode32 (ms / 占比) |
|---:|---|---:|---:|---:|---:|
| 1 | `linear_ms`（含路由/共享 MoE + 投影） | 3875.5（56.3%） | 4875.4（68.5%） | 1679.3（71.5%） | 2164.2（79.1%） |
| 2 | `cpu_ms`（Norm/残差/RoPE/门控/Router/共享 SwiGLU） | 1455.9（21.1%） | 431.0（6.1%） | 423.5（18.0%） | 141.6（5.2%） |
| 3 | `gdn_ms`（GDN mixer） | 1271.5（18.5%） | 567.5（8.0%） | 0.0（0%） | 0.0（0%） |
| 4 | `attention_ms`（GQA 核心） | 246.7（3.6%） | 154.6（2.2%） | 233.3（9.9%） | 139.2（5.1%） |
| 5 | `head_ms`（W8 输出头） | 0.0（0%） | 1077.1（15.1%） | 0.0（0%） | 286.4（10.5%） |
| 6 | **合计** | **6887.3（74.3 tok/s）** | **7121.4（111.3 ms/tok）** | **2349.1（109.0 tok/s）** | **2735.9（85.5 ms/tok）** |

#### 35B-A3B 流式 + DSpark 3 Decode 细分预算（10/26 诊断 trace）

来源：[MINICPMV47_DECODE_STRATEGY_20261026.md](MINICPMV47_DECODE_STRATEGY_20261026.md)（8 GB H88K + 本地 NVMe，40 槽，DS3，完整 top-8，总计 **135.0 ms/output**）：

| 序号 | 互斥阶段 | 耗时 (ms/output) | 占比 |
|---:|---|---:|---:|
| 1 | 路由专家 complete-call（含 CPU 中间激活/量化与 NPU 执行） | 29.38 | 21.8% |
| 2 | 冷专家 record 等待 + 主线程导入/槽交换 | 30.35（等待 23.18 + 导入 7.17） | 22.5% |
| 3 | 草稿生成（5 层 FP16 DSpark + 共享 W8 head + Markov） | 19.37 | 14.3% |
| 4 | Mixer 输入/输出投影 | 14.97 | 11.1% |
| 5 | Router、LES 预测与需求记账 | 8.25 | 6.1% |
| 6 | CPU GDN（30 层） | 7.20 | 5.3% |
| 7 | 共享专家（40 层 W8A8） | 6.55 | 4.9% |
| 8 | 分页剩余编排 | 5.55 | 4.1% |
| 9 | 目标输出头（M4 摊薄后） | 5.20 | 3.9% |
| 10 | Attention、commit 与其余外层开销 | 8.17 | 6.1% |

### 2.3 MoE 源码级核心瓶颈

1. **【35B-A3B Prefill】30 层 GDN 被 `moe.is_none()` 一刀切挡在了 NPU 之外**：
   - `src/model/qwen35/load.rs`（L453–459）写死 `if moe.is_none() && ...` 才启用 `Scratch::with_npu(...)`。35B-A3B 的 30 层 GDN 维度与 Qwen3.5-4B 完全相同，却全走 CPU（`gdn_backend: cpu-fp32-cpp-neon`），占常驻 pp512 的 **18.5%（1271.5 ms）**。
   - 35B-A3B 常驻只占用 11/15 个 IOMMU domain（流式更少），将 GDN prefill `Scratch` 挂到独立空闲 domain 即可安全放开，预计常驻 pp512 直接省 **~420–550 ms（+7%–9%）**。
2. **【35B & 15B Prefill】共用 `qwen35` CPU 缺口 + 35B `shared_gate` 派发灾难（`cpu_ms` 占 18%–21%）**：
   - `src/model/qwen35/moe.rs`（L444–454）对 35B 的 `shared_gate`（仅 `[1, 2048]` 一行权重）在 `for row in 0..rows` 循环内逐行调用 `e.cpu.dense_head`，pp512 触发 **40 层 × 512 行 = 20,480 次 Rayon `pool.install` 派发**，且随后用单线程标量循环做缩放累加。
   - 两款模型共用 Qwen3.5-4B 的单线程 `rms_norm`、标量 `exp()` 的 `sigmoid_gate`（15B-A2.5B 全 28 层均为 gated GQA，是 4B 的 3.5 倍）、单线程双遍 `sin_cos()` 的 `MRope`，以及 35B 的 30 层 GDN 输入投影 1.44 GiB scatter 拷贝。
   - `src/model/qwen35/moe/routing.rs`（L48–120）中 `Softmax`（35B）对全部 256 专家做全排序而非 `select_nth_unstable_by`，且多行 `select` 为单线程。
3. **【35B & 15B 常驻 Decode + Prefill】Routed W4 + Shared W8 联合调度已就绪但未接入**：
   - `native/rk_npu_matmul/src/rk_npu_moe_w8.cpp`（`mixed_chain`）与 `src/npu/moe.rs::load_moe_with_shared`（L75–150）已在 Ling3tiny 上验证单层 FFN **M1 快 19%–21%、M9 快 7.5%、M25 快 5.6%**（[MOE_ROUTED_SHARED_JOINT_20261023.md](MOE_ROUTED_SHARED_JOINT_20261023.md)），但 `src/model/qwen35/moe.rs`（L298–316）仍串行拆分执行 `routed` 与 `shared`。
   - **35B-A3B**（`top_k=8`、`F_shared=F_routed=512`）只需在 `rk_npu_moe_w8.cpp`（L896–901）的 `combine` 支持传入 per-row `shared_gate[token]` 标量即可接入；**15B-A2.5B**（无 `shared_gate`、`F_shared=F_routed=512`）只需解除 `mixed_chain` 当前 `top_k <= 8` 的限制。
4. **【35B 常驻/投机 Decode】原生短序列按通道并行漏掉了 `top <= 8`**：
   - `native/rk_npu_matmul/src/rk_npu_moe_w8.cpp`（L884）写死 `const bool by_channel = top > 8 && rows < threads;`。12/13 该改动让 15B-A2.5B decode 提速 **+7.53%**（[MINICPM5_MOE_K1024_TOP16_20261213.md](MINICPM5_MOE_K1024_TOP16_20261213.md)），但 `top > 8` 把 35B-A3B（`top = 8`）的 AR（M1）与 M2/M3 验证排除在外，导致单核串行做 combine、3 个大核空转。放宽为 `rows < threads && top >= 4` 即可零成本受益。
5. **【35B & 15B 流式 Paged】`src/model/experts/paged.rs` 的四处高额软件浪费**：
   - **单线程跨步归约 + 巨型 `contributions`**：`paged.rs`（L628–641）按 `row → col → rank` 顺序、内层跨步 8 KiB 单线程标量归约。15B-A2.5B 逻辑块 1024 行 × top-16 下 `contributions` 达 **128 MiB**，先 `scatter` 写再单线程跨步读，27 层累计 **~6.9 GiB** 流量；改为按组直接 `accumulate` 进 `output` 或 Rayon+NEON 并行可同时砍掉内存和数百毫秒。
   - **按 assignment 展开拷贝并重复量化 8–16 遍**：`paged.rs`（L754–780）对每个 hot/cold 组拷贝展开 `self.input` 再调 `rk_npu_moe_w8_run_f32`（15B prefill 额外拷贝 3.45 GiB），同一 token 被重复量化最多 `top_k` 次；可改用已有 [rk_npu_moe_w8_run_quantized](../native/rk_npu_matmul/include/rk_npu_moe_w8.h#L175) 每层预量化一次复用。
   - **流式 Decode 未把 `shared`（6.55 ms/tok）塞进冷读等待窗口（23.18 ms/tok）**：`moe.rs`（L300–316）等冷专家全部读完算完才执行 `self.shared`，应将 `shared` 提前到发完冷需求 + 算完 hot 专家之后、阻塞 `take_any` 之前。
   - **15B-A2.5B 流式 16 槽与 top-16 失配**：专家库仅 6.90 GB（RSS 4.70 GiB），但 16 槽刚好等于单 token 需求，DS3 M4 验证并集 35–55 个专家直接冲刷整个热缓存；8 GB 板上可将缓存提至 25%–35%（40–56 槽，增占 ~1.7–2.4 GiB）并结合一次性冷专家不入持久热槽策略。
6. **【MoE Native 通用深水区】`rk_npu_moe_w8.cpp` 内部三段全串行 + 热路径堆分配**：
   - `rk_npu_moe_w8.cpp`（L748–750）每次 `run_tile` 都在栈上新建 `gi, di, g4, d4, all, copies(jobs.size()), middle` 多个 `std::vector`（prefill 时 `jobs.size()` 达 160–256），应改为 Workspace 成员复用。
   - 整个 `run_tile` 严格串行 `gather → gate/up (NPU) → sync → middle (CPU) → sync → down (NPU) → sync → combine (CPU)`（Ling3tiny Perfetto 实测 MoE CPU 中段 + combine 占整模 prefill **22.3%**）。将 prefill `jobs` 分为两波交替提交重叠 NPU 与 CPU `middle` 是大 M MoE 提效的核心方向。

### 2.4 现有数据缺口（后续补齐）

- **15B-A2.5B** 尚缺带 NoC 带宽和 `linear_ms` 细拆（routed MoE CPU 中段 vs NPU 提交 vs shared FFN vs GQA 投影）的 Perfetto profile，以及 12/13 版本 C（K1024 + 原生 top-16）在 DSpark 3（常驻 + NVMe 流式高槽数）下的复测。
- **35B-A3B** 尚缺常驻模式的 Perfetto/NoC 细拆（尤其拆出 routed MoE 与 mixer 投影各自的占比），以及开启 NPU GDN prefill 后的配对实测。

---

## 第三部分：已证伪 / 低性价比方向（避坑清单）

| 序号 | 方向 | 既有板测结论 | 出处 |
|---:|---|---|---|
| 1 | Prefill 将 W4 改 W8A8（含 NPU 归约 / DCOMP / M64×2） | M128 完整 FFN 慢 +8.6% ~ +98.8%，额外占 2.5 GiB | [IRQ_W8A8_TP_EVAL_20261102.md](IRQ_W8A8_TP_EVAL_20261102.md) |
| 2 | 算子内多核改为 Megatron TP2 / TP3 | M128 FFN 慢 +21.2% ~ +42.6%；M1 TP3 仅 −0.4% | [IRQ_W8A8_TP_EVAL_20261102.md](IRQ_W8A8_TP_EVAL_20261102.md) |
| 3 | W4A8 缩小 M tile 或只切尾 N tile | 任务数增加导致完整调用变慢 | [QWEN3_W4A8_UTILIZATION_20261020.md](QWEN3_W4A8_UTILIZATION_20261020.md) |
| 4 | W4A8 尾部归约 / 反量化搬上 NPU | 并发期间 CPU 变慢，整体慢 +5.7% ~ +9.1% | [QWEN3_W4A8_PIPELINE_REVIEW_20261020.md](QWEN3_W4A8_PIPELINE_REVIEW_20261020.md) |
| 5 | 补齐 MTP 浮点投影调优提速 Decode | 累计 `mtp_decoder_ms` 仅 8%–10%，补齐 14 组无净提速 | [MTP_TUNING_FEASIBILITY_20261028.md](MTP_TUNING_FEASIBILITY_20261028.md) |
| 6 | GQA Attention 整链搬上 NPU 或 Mali GPU | 全 NPU 慢 +5.7% ~ +13.2%；Mali 慢 5× 以上 | [ATTENTION_PREFILL_LIMITS_20261118.md](ATTENTION_PREFILL_LIMITS_20261118.md) |
| 7 | W8A8 无损压缩（DCOMP）作为通用提速手段 | 省 11.4% GEM 内存，稳态速度 −0.25% ~ −0.47% | [W8A8_LOSSLESS_BENCH_20261027.md](W8A8_LOSSLESS_BENCH_20261027.md) |
| 8 | 35B MoE Router 搬上 NPU TF32 或盲目扩到 DS7/DS15 | TF32 router 整模略慢（7.93→7.72 tok/s）；DS7 拒绝与冷读开销反超收益（−13% ~ −16%） | [MINICPMV47_DECODE_STRATEGY_20261026.md](MINICPMV47_DECODE_STRATEGY_20261026.md)、[MINICPMV47_DSPARK_REBENCH_20261029.md](MINICPMV47_DSPARK_REBENCH_20261029.md) |

---

## 第四部分：跨模型分阶段优化计划

| 序号 | 批次 | 受益模型 | 阶段 | 目标与改动项 | 预期收益 | 风险与验收标准 |
|---:|---|---|---|---|---|---|
| 1 | **Phase 1A（跨模型纯 CPU 速胜包）** | **4B / 35B / 15B** | **P + D** | ① `rms_norm` 并行+NEON+融合 residual、`sigmoid_gate` 改用已有 NEON `exp()`、GQA `split+norm+MRope` 并行化与 cos/sin 缓存；② 修复 35B `shared_gate` 逐行 Rayon 派发与标量累加；③ GDN M=1 消除 Rayon 切换、conv clone 和 qkv 拷贝；④ 放宽 `rk_npu_moe_w8.cpp` `by_channel` 门控并复用 `run_tile` 临时 vector | 4B pp512 **+6%**；15B（28 层 gated GQA）与 35B（40 层 norm+shared_gate）prefill 降幅更显著；35B decode 补齐 4 核 combine | 极低风险；固定输入 logits 逐位或 1e-7 级对齐 + 无 trace ABBA 板测 |
| 2 | **Phase 1B（零风险低挂果实）** | **4B / 35B** | **P + D** | ① GDN 输入投影拆连续缓冲消除 1.15–1.44 GiB scatter 拷贝，并将 `2560/2048×64` W8 迁 CPU NEON（与 NPU 重叠）；② Rust 接入已实现的 `rk_npu_w4a8_run_ffn_f32`（4B 29 层 + Qwen3）；③ 35B-A3B 绑定独立空闲 domain 放开 NPU GDN prefill | 4B pp512 **再 +3.5%**（累计 → ~192 tok/s）、tg128 **+2%**；35B 常驻 pp512 **+7%–9%** | 需核对 35B NPU GDN 的 domain IOVA 与 prefix checkpoint 恢复一致性 |
| 3 | **Phase 2（Prefill 深水区）** | **4B / 35B / 15B** | **P** | ① GDN prefill 每层 NPU native 状态驻留 + chunk64 间 CPU/NPU 异步流水；② W4A8 非最终归约均衡 + 输出同步/消费流水 + 按融合入口重调分块；③ Native MoE Prefill 两波 CPU/NPU 流水（重叠 `middle` 与 `gate/down`） | 4B pp512 **→ 205–220 tok/s**、pp4096 显著提速；MoE prefill 掩盖 ~20% CPU 中段 | 覆盖 prefix checkpoint、取消/回滚、双 ubatch 与逐位/1e-7 数值回归 |
| 4 | **Phase 3（MoE 联合调度与流式改造）** | **35B / 15B** | **D + P** | ① 常驻接入 Routed W4 + Shared W8 联合调度（35B 补 per-row `shared_gate`，15B 解除 `mixed_chain` top-8 限制）；② `paged.rs` 消除单线程跨步归约与 128 MiB `contributions`、复用 `rk_npu_moe_w8_run_quantized`、流式将 `shared` 插入冷读等待窗口；③ 15B 流式提高缓存槽占比（25%–35%）并探索一次性冷专家不入持久热槽 | 35B/15B 常驻 FFN 提速 **10%–20%**；流式 P/D 与 15B 流式 decode 显著改善 | 常驻/流式完整 logits 逐位一致；8 GB H88K 无换页回归 |
| 5 | **Phase 4（Decode 破带宽墙 & 长上下文）** | **4B / 35B / 15B** | **D（+ 长 P）** | ① 固化 NPU IRQ 绑核（+2%）；② 旋转 C7 适配 DFlash / 多步投机及轻量化草稿 head、减少 verify 状态拷贝；③ 评估 LM head W4/混合量化与 GDN BF16/FP16 state；④ 补齐 8K–64K 调优缓存 + NPU 直接消费 **INT8 KV Cache** | 4B 投机 decode **+30%~100%+**，AR **+15%–18%**；64K decode **+25%–30%**、RSS −2 GiB | 完整 32 窗 WikiText-2 PPL（<1% 门禁）与长上下文检索回归 |
