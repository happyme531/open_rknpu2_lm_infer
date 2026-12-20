# 自适应投机长度与自适应 LES 预取（MiniCPM5-15B-A2.5B 板端对照）

2026-12-20。参考 `IPADS-SAI/Mobiinfer-Android` 的 `common/speculative-adaptive.h` 与 `src/llama-moe-adaptive-prefetch.h`，在 `open_rknpu2_lm_infer` 的纯 Rust 调度层实现两项**默认开启**、100% 数学无损的优化，并在 RK3588（`zt-firefly`）上用 **MiniCPM5-15B-A2.5B-W4A8-Mixed + MiniCPM5-15B-A2.5B-DSpark** 完成逐字节一致性校验与性能对照。

## 1. 改动与开关

| 序号 | 模块 | 实现内容 | CLI 开关 |
|---:|---|---|---|
| 1 | `src/speculative/adaptive.rs` | 纯策略状态机：常驻/高命中率路径按接受率 EMA、连胜/连败滞回动态调节 `n_max` 与 `p_min_low`/`p_min_ext`；流式低命中率 MoE 路径在线估计删失几何接受率、分位置条件存活率，并将 draft 与 verify 计算成本分别按计划草稿数与验证草稿数建模（辅以 `delta_cold / m^0.85` 的 I/O 成本模型），按预测 `TPS(k)` 调优 `n_max`；`caller_n_max <= min_draft.max(1)` 零开销旁路；纯函数 `select_optimal_length()` 求最大净吞吐 $U(k) = (1 + \sum_{j=1}^k S_j)/(1 + \alpha k)$ 并支持 `p_surv_min` 早停 | 默认开启；`--no-spec-adaptive` 关闭；可调 `--spec-adaptive-min`（默认 2）、`--spec-adaptive-row-cost`（默认 0.10）、`--spec-adaptive-p-surv-min`（默认 0.08） |
| 2 | `src/speculative/driver.rs` | `DraftOptions` 分离调用方静态 `p_min` 与自适应 `p_min_adapt`/`p_min_ext`（前 `min_draft` 行严格保留静态 `p_min`，`> min_draft` 行叠加自适应阈值）并支持步内置信度截断；达到 `min_draft` 后若累积存活率低于 `p_surv_min` 即在下一行 `markov_w2` 前早停；本轮实际预算 `<= min_draft.max(1)` 且静态 `p_min == 0`、无需显式采集置信度时跳过全词表置信度计算 | 同上 |
| 3 | `src/model/experts/prefetch.rs` | 驻留率与效用感知的 `AdaptivePrefetchController`：档位阶梯（`top_k >= 6` 为 `[top_k, 4, 0]`）、初始化与切换统一按驻留率与单专家字节设置 `uncached_cap`（禁用时报告 `null`）、滚动窗口预取命中效用动态调节、按热槽自给命中率 `hit_pct` 降档、低驻留防抖、失配升档与长 prefill 主动恢复 | 默认开启；`--no-expert-adaptive-prefetch` 关闭 |
| 4 | `src/model/experts/paged.rs`、`src/model/qwen35/moe.rs`、`src/model/qwen35/prefill.rs` | `Paging` 新增步级遥测累加（`begin_step`/`finish_step`）、`on_prefill()`、`last_step_telemetry()`、`clear_step_telemetry()`、`should_run_les()` 与按预测权重聚合排序截断冷队列的 `predict_weighted()`（在 `predictions[layer]` 保留完整正权重预测以维持热槽 LRU 保护与 `les_correct/les_total` 口径；`LES prediction` 时间线事件统一分别记录完整预测 `experts` 与实际入队 `enqueued`）；流式逻辑 prefill 路径（`prompt_chunk`）与多块 prefill 完成处均通知控制器 | 同上 |
| 5 | `src/model.rs`、`src/model/speculation.rs`、`src/engine.rs`、`src/cli.rs`、`src/model/qwen35/{load,runtime,execution,multimodal,transaction}.rs` | 新增 `LanguageModel::speculation_adaptive()` 与 `moe_step_telemetry()` 默认接口，将两项开关与 `timings.spec_adaptive` / `stats.expert_paging.adaptive_prefetch` 统计接入引擎 | 两项在 CLI 与模型配置中均默认开启 |

## 2. 测试环境与方法

- 平台：`zt-firefly`（RK3588，32 GB RAM），`run_board.py --wait-lock` 固定大核 `policy4`/`policy6` 为 2.4 GHz、NPU 1.0 GHz、DMC 2.112 GHz，期间温度 45.3–47.2 °C，结束后 `restore_errors` 为空。
- 模型与配置：`MiniCPM5-15B-A2.5B-W4A8-Mixed` + `MiniCPM5-15B-A2.5B-DSpark`，`ctx=1024`、`ubatch=128`、`threads=4`、`cpu-mask=0xf0`、`npu-mask=7`、`expert-min-weight=0`，复用 `release-bench-dspark/tune-cache`，`--temp 0 --top-k 0 --top-p 1 --seed 42 -n 129`。
- 专家库：`/dev/shm/m15_store`（tmpfs）＋ `--expert-buffered-io`。
- 输入：
  - **Prompt A**：`release-bench-dspark/prompt-512.txt`（代码请求，高接受率）。
  - **Prompt B**：中文边缘端 MoE 权衡分析开放问答（中低接受率）。
- 单元测试：`cargo test --lib` 在板端执行，**228 passed, 0 failed, 43 ignored**（含 `speculative::adaptive` 与 `model::experts::prefetch` 全部新单测）。
- 无损门控：全部 16 组运行均通过 `cmp` 校验，Prompt A 与 `res_A_ds3.stdout`、Prompt B 与 `res_B_ds3.stdout` **逐字节完全一致**（`ALL_BYTE_IDENTICAL_OK`）。

## 3. 板端实测结果

每项配置单次运行；`exp/ctr/trn` 分别为跨步扩展/收缩/步内截断次数；`rd_GB`/`disc_GB`/`unused` 分别表示总读字节、被丢弃预测字节和未使用预测次数；`cap`/`eff` 为结束时的 `uncached_cap`/`effective_depth`（关闭自适应预取时 `cap` 不适用，记为 `—`）。

### 3.1 常驻模式（Resident）

| 序号 | 用例 | pp (tok/s) | Decode (tok/s) | vs DS3 | vs DS7 | accept_len | prop / acc / rnd | draft (ms) | verify (ms) | exp/ctr/trn | avg_k |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `res_A_ds3` | 89.46 | 15.171 | — | — | 3.122 | 123 / 87 / 41 | 1936.4 | 6292.2 | 0/0/0 | — |
| 2 | `res_A_ds7` | 91.18 | 18.486 | +21.9% | — | 5.120 | 174 / 103 / 25 | 1535.3 | 5217.5 | 0/0/0 | — |
| 3 | `res_A_adapt` | 89.99 | **19.278** | **+27.1%** | **+4.3%** | 4.741 | 129 / 101 / 27 | 1552.5 | 4917.0 | 3/0/13 | 4.78 |
| 4 | `res_B_ds3` | 73.19 | 8.675 | — | — | 1.730 | 217 / 54 / 74 | 3403.8 | 10930.2 | 0/0/0 | — |
| 5 | `res_B_ds7` | 74.65 | 6.934 | −20.1% | — | 1.778 | 485 / 56 / 72 | 4263.9 | 13770.7 | 0/0/0 | — |
| 6 | `res_B_adapt` | 75.14 | **8.867** | **+2.2%** | **+27.9%** | 1.641 | 167 / 50 / 78 | 3342.2 | 10661.0 | 7/9/11 | 2.14 |

### 3.2 流式模式（Stream，tmpfs buffered I/O）

| 序号 | 用例 | pp (tok/s) | Decode (tok/s) | vs DS3 | vs DS7 | accept_len | prop / acc / rnd | draft (ms) | verify (ms) | exp/ctr/trn | avg_k | rd_GB | disc_GB | unused | wait (ms) | cap / eff |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `str8_A_ds3` | 43.20 | 5.889 | — | — | 3.122 | 123 / 87 / 41 | 1892.1 | 19627.5 | 0/0/0 | — | 75.23 | 12.08 | 8485 | 271.4 | — / 16 |
| 2 | `str8_A_ds7` | 43.00 | 6.543 | +11.1% | — | 5.120 | 174 / 103 / 25 | 1536.7 | 17855.5 | 0/0/0 | — | 68.72 | 6.71 | 6956 | 229.4 | — / 16 |
| 3 | `str8_A_adapt_spec` | 43.01 | **6.941** | **+17.9%** | **+6.1%** | 4.000 | 116 / 96 / 32 | 1720.1 | 16550.0 | 7/2/19 | 3.62 | 64.96 | 9.45 | 7021 | 236.5 | — / 16 |
| 4 | `str8_A_adapt_both` | 43.16 | **6.918** | **+17.5%** | **+5.7%** | 3.556 | 112 / 92 / 36 | 1795.2 | 16516.1 | 6/3/17 | 3.11 | **57.72** | **1.06** | **670** | 251.0 | 8 / 16 |
| 5 | `str8_B_ds3` | 28.28 | 3.611 | — | — | 1.730 | 217 / 54 / 74 | 3333.8 | 31691.8 | 0/0/0 | — | 102.84 | 18.45 | 12740 | 435.1 | — / 16 |
| 6 | `str8_B_ds7` | 28.30 | 2.617 | −27.5% | — | 1.778 | 485 / 56 / 72 | 4268.8 | 44214.8 | 0/0/0 | — | 140.68 | 17.83 | 16750 | 492.9 | — / 16 |
| 7 | `str8_B_adapt_spec` | 28.23 | 3.798 | +5.2% | +45.1% | 1.600 | 160 / 48 / 80 | 3298.7 | 29975.7 | 0/2/6 | 2.00 | 95.24 | 17.94 | 12039 | 446.0 | — / 16 |
| 8 | `str8_B_adapt_both` | 28.36 | **3.971** | **+10.0%** | **+51.7%** | 1.600 | 159 / 48 / 80 | 3300.2 | 28497.5 | 0/2/6 | 1.99 | **78.74** | **2.34** | **1470** | **407.2** | 8 / 16 |
| 9 | `str40_A_ds3` | 45.69 | 9.467 | — | — | 3.122 | 123 / 87 / 41 | 1886.2 | 11418.9 | 0/0/0 | — | 34.93 | 7.65 | 4857 | 144.9 | — / 16 |
| 10 | `str40_A_adapt_both` | 45.34 | **11.116** | **+17.4%** | — | 4.267 | 123 / 98 / 30 | 1649.4 | 9691.6 | 6/4/16 | 4.10 | **29.17** | **3.19** | **2006** | **113.6** | 8 / 16 |

所有用例 `Untuned shape:` 警告数均为 `1`（与基线 `res_A_ds3` 相同，均为 DFlash `M=1 K=2048 N=4096`），未出现动态验证行数触发未调优性能悬崖的问题。

### 3.3 默认开启后的流式 8% 回归复测

在 `zt-firefly` 固定时钟下以默认开启配置复测流式 8%（所有 stdout `cmp` 逐字节一致）：

| 序号 | 用例 | Decode (tok/s) | vs `off_ds3` | accept_len | prop / acc / rnd | avg_k | rd_GB | disc_GB | unused | wait (ms) | LES 命中 | cap |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `off_A_ds3`（全关） | 6.110 | — | 3.122 | 123 / 87 / 41 | — | 73.67 | 10.64 | 8480 | 433.4 | 83.50% | — |
| 2 | `def_A_ds3`（默认开，`n_max=3`） | **6.390** | **+4.6%** | 3.048 | 116 / 86 / 42 | 2.76 | **63.08** | **0.87** | **542** | 484.8 | 83.07% | 8 |
| 3 | `def_A_ds7`（默认开，`n_max=7`） | **7.560** | **+23.7%** | 4.267 | 119 / 98 / 30 | 3.97 | **55.56** | **0.54** | **336** | 443.5 | **85.03%** | 8 |
| 4 | `off_B_ds3`（全关） | 3.727 | — | 1.730 | 217 / 54 / 74 | — | 101.43 | 17.20 | 12744 | 604.1 | 87.25% | — |
| 5 | `def_B_ds3`（默认开，`n_max=3`） | **4.077** | **+9.4%** | 1.620 | 162 / 49 / 79 | 2.05 | **79.13** | **2.10** | **1312** | 682.1 | 85.67% | 8 |
| 6 | `def_B_ds7`（默认开，`n_max=7`） | **4.091** | **+9.8%** | 1.620 | 161 / 49 / 79 | 2.04 | **78.81** | **2.13** | **1336** | 635.6 | 85.64% | 8 |

> 注：本轮对照与 3.2 节之间工作区合入了其他并行任务的 CPU 算子改动，因此绝对速度基准略有变化；表内 `off_*` 与 `def_*` 使用同一二进制、同一次固定时钟运行，可严格直接比较。关闭自适应预取时走全量预测路径，`uncached_cap` 不适用。

## 4. 分析与边界

- **自适应投机同时消除了静态 DS3 与静态 DS7 的两难**：代码请求（Prompt A）下常驻 `19.278 tok/s`（比 DS3 快 **27.1%**，比 DS7 快 **4.3%**），流式 8% `def_A_ds7` 达到 **`7.560 tok/s`**（比 `off_A_ds3` 快 **23.7%**）；中文开放问答（Prompt B）下自动将平均验证长度收到 `2.04–2.14`，流式 8% 默认 `n_max=3` 即提速 **+9.4%**，`n_max=7` 提速 **+9.8%**。
- **按权重截断 LES 预取显著砍掉废读**：按 3.2 节 `adapt_both` 对照 `adapt_spec` 的单变量拆分，加权预取单独使流式 8% 总读量下降 **11.1%–17.3%**（Prompt A `64.96 → 57.72 GB`，Prompt B `95.24 → 78.74 GB`），丢弃预测字节下降 **87.0%–88.8%**（`9.45 → 1.06 GB`、`17.94 → 2.34 GB`），无用预测下降 **87.8%–90.5%**（`7021 → 670`、`12039 → 1470`），Prompt B 解码吞吐再提升 **+4.6%**（`3.798 → 3.971 tok/s`）。3.3 节两项优化叠加后，总读量相对全关 `off_ds3` 下降 **14.4%–24.6%**，丢弃预测字节下降 **87.6%–94.9%**（`10.64 → 0.54 GB`、`17.20 → 2.13 GB`），无用预测下降 **89.5%–96.0%**。
- **`les_correct/les_total` 随验证批量变化小幅波动**：在保留完整正权重预测作为热槽 LRU 保护与命中统计口径的前提下，3.3 节中 `les_correct/les_total` 相对 `off_ds3` 变化为 Prompt A DS3 **−0.43 pp**（`83.50% → 83.07%`）、A DS7 **+1.53 pp**（`83.50% → 85.03%`）、B DS3 **−1.58 pp**（`87.25% → 85.67%`）、B DS7 **−1.61 pp**（`87.25% → 85.64%`），整体位于 **83.1%–85.7%** 区间，变化方向与平均验证长度缩扩（Prompt B `avg_k` 降至 `2.04–2.05`，Prompt A DS7 扩至 `3.97`）一致。
- **边界与待测项**：
  1. 本轮为每项单次测量，专家库位于 tmpfs（`buffered-io`），读取带宽远高于物理存储；流式节省的 **18–22 GB** 读取量与 **90–96%** 废预测在物理 NVMe/eMMC `O_DIRECT` 场景下的端到端提速预计更明显，仍需在真实 NVMe 板上复测确认。
  2. 两项特性现已**默认开启**，如需退回固定长度与全量 LES 预取，可传入 `--no-spec-adaptive` / `--no-expert-adaptive-prefetch`。
  3. 40% 缓存下 `effective_depth` 仍停留在 `16`（`uncached_cap` 已降至 `8`），未触发彻底关闭 LES router（`pf_d/u/s = 0/0/0`），原因是 MiniCPM5 单步 16 槽/层到 64 槽/层下的自给命中率尚未达到 93.5% 的零深度阈值；更高缓存比例或更长对话下可进一步观察 `skipped_les_routers`。
