# RK3588 上 Qwen3.5、MiniCPM5 与 Qwen3 的 Phase 1 实测（2026-12-20）

下表为单流 WikiText-2 连续输入的吞吐量，单位为 token/s。变化量均相对同板基线。

| 序号 | 模型与板号 | 阶段 | 基线 | 1A | 1A + 1B | 最终变化 | 基线范围 | 优化后范围 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Qwen3.5-4B · 02 | pp512 | 168.198 | 171.000 | 172.295 | +2.44% | 166.887–170.058 | 170.186–175.699 |
| 2 | Qwen3.5-4B · 02 | tg128 | 8.016 | 8.088 | 8.234 | +2.72% | 7.994–8.040 | 8.218–8.246 |
| 3 | MiniCPM5-15B · 03 | pp512 | 103.538 | 108.512 | — | +4.80% | 103.184–103.759 | 108.162–108.743 |
| 4 | MiniCPM5-15B · 03 | tg64 | 9.840 | 9.899 | — | +0.60% | 9.824–9.857 | 9.885–9.916 |
| 5 | Qwen3-4B · 04 | pp512 | 191.479 | — | 191.743 | +0.14% | 190.214–192.624 | 189.879–193.505 |
| 6 | Qwen3-4B · 04 | tg64 | 7.891 | — | 7.920 | +0.38% | 7.878–7.920 | 7.876–7.978 |

Qwen3.5 的 1A 相对基线 pp512 变化 +1.67%，tg128 变化 +0.90%。1B 相对 1A 分别为 +0.76% 和 +1.81%。prefill 没有达到计划中的 +6% 与追加 +3.5% 预期。各版本仅四个正式样本，较小的差异需要结合样本范围判断。

- Qwen3.5 的 pp512 中，CPU 阶段从 263.9 降至 150.2 和 149.9 ms。GDN 阶段同期从 715.5 变为 777.8 和 787.5 ms。其中 GDN 输入准备的计时从 125.4 增至 163.9 ms，硬件执行时间从 186.1 变为 189.0 ms。GDN 准备变慢的原因尚未定位。1B 相对 1A 的 linear 阶段减少 31.8 ms。tg128 的 GDN 耗时从 992.5 降至 893.2 ms。
- MiniCPM5-15B 的 pp512 CPU 阶段从 913.9 降至 713.8 ms。该模型没有 GDN，第 0 层 Dense FFN 为 W8，性能只对比 1A，合并版另做完整数值回归。
- Qwen3-4B 只接入 1B 的 FFN 融合，前后吞吐范围重叠，本轮没有观察到稳定加速。

Qwen3.5 按基线、1A、合并版、合并版、1A、基线执行。MiniCPM5-15B 和 Qwen3-4B 采用 ABBA，分别比较基线与 1A、基线与合并版。MiniCPM5-15B 在中间额外插入一次合并版数值检查。

## 实现范围

- **1A** 在每个 CPU 线程内交错处理四行 RMSNorm，保持各行的 FP32 累加顺序。残差与平方和共用一次遍历，缩放用 NEON。GQA 按行并行拆分 Q 和门控，Q、K 直接归一化到目标缓冲区，按执行通道、行和三轴位置缓存旋转角的正弦与余弦。
- **1A** 单 token GDN 直接使用卷积输出里的 Q/K/V 切片，门控归一化省去 Rayon 派发，CPU 路径在递推成功后才推进卷积历史。验证路径保留部分接受所需的 K/V 记录。native MoE 复用每个 workspace 的调度和 gather 容器，短序列在 `top >= 4 && rows < threads` 时按通道并行，保持 rank 累加顺序。
- **1B** 将 Qwen3.5-4B 的 QKV/Z 和 a/b 写入两段连续空间，复用原有 mixed 缓冲区。W8 分支使用相同的动态 A8 打包和逐通道反量化，CPU SDOT 与原执行通道上的 W4 投影重叠。pp512 中 24 层合计省去 576 MiB 的行复制，按读加写计 1.125 GiB。运行时统计的 W8 投影对象从 28 个降到 4 个，24 层均命中 CPU 门控。
- **1B** 同一后端上的 W4 gate/up 和 W4 down 调用 `rk_npu_w4a8_run_ffn_f32`，复用 SwiGLU 生成的逐行量化尺度。Qwen3.5-4B 有 29 层满足权重条件，Qwen3-4B 有 33 层。需要补行、W8 down、分段投影和导出中间张量时保留相应的分步执行路径。

## 复现口径

1. 源码基于 runtime `7f33fd9` 的开工工作树和 native `ce4e2ec`。三组计时固定开工时已经存在的改动，隔离同期的推测解码及专家预取修改。Rust 1.95.0、GCC 12.2，在 node05 原生构建。使用默认模型集、release、`CARGO_PROFILE_RELEASE_LTO=false`、`CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8`，关闭 trace 和调优，使用内置策略。
2. 模型取自 `/home/zt/mnt/3090x4/llm/w4a8_quant/transfer/publish/`。按模型分别用各自 tokenizer 编码 `/home/zt/mnt/3090x4/llm/w4a8_quant/perplexity-data/wiki.test.raw`，每次执行相同的连续 token。板端缓存统一为 `/home/firefly/.cache/q35-phase1/`。三组主测均为单流、单 ubatch、128 行、上下文容量 1024、attention tile 512、无投机，15B 专家常驻。
3. 使用 [paired.rs](paired.rs) 直接调用 runtime，按顺序接收模型目录、输出名、ubatch 数、提示长度、续写长度和正式轮数。在运行目录将语料命名为 `wiki`。每轮清空状态并完成 prepare，prefill 只计 `model.prefill`，不含输出头。随后逐个送入真实续写 token，decode 累加每次 `model.forward` 用时，含每步输出头。计时排除加载、分词、准备、采样、统计与文件写出。
4. 每进程预热一次（rep 0），主测再跑两次，每个版本两次独立加载，共四个正式样本。表中为各次 tok/s 的算术平均。每次预热额外导出全部续写步的 FP32 logits，检查有限值并在板端逐字节与该模型首个基线文件比较。[逐轮数据](samples.json) 包含输入 token、原始速度、阶段毫秒和比较字节数。仅有 rep 0 的记录只用于数值回归。
5. 使用共享提交锁，CPU4–7 固定 2.4 GHz、四线程、NPU 三核固定 1 GHz。无 DMC devfreq，DDR 只在进程前后从 `scmi_clk_ddr` 读取，均为 2.112 GHz。使用 `OMP_WAIT_POLICY=PASSIVE`、`GOMP_SPINCOUNT=0`。内核 5.10.198，RKNPU 0.9.6。每个模型只作同板比较。

## 数值和覆盖范围

- 五个发布模型的续写 logits 都与各自的基线逐位一致。Qwen3.5-4B 比较 128 步，MiniCPM5-15B 和 Qwen3-4B 各比较 64 步。Granite-4.2-3B 和 MiniCPM5-2B 只做 pp128 后 8 步回归，用于检查混合精度和 W8 down 回退。
- sigmoid 保留 `expf`，NEON 处理符号选择、分母、除法和乘法。板端以 `i / 50`（−4000 到 4000）验证，原有向量指数近似会让 8001 个 sigmoid 中的 2287 个改变舍入，最大绝对差 1.1920929e−7。这是算子对照，整模对比使用保留 `expf` 的版本。
- node05 在隔离的合并版上通过 232 项库测试、16 项 CPU 层测试和 3 项独占 NPU 测试。独占测试覆盖 GDN 阈值切换与状态交接、线性层补行及 SwiGLU、W4 FFN 与分步结果对照。纳入同期工作树改动后又通过 234 项库测试和 16 项 CPU 层测试。
- Qwen3.5 前缀恢复的 248320 个 logits、GDN 状态、卷积历史、分支重算和工作区复用通过，覆盖 NPU TF32 与 CPU FP32 的尾段恢复。native MoE API 测试通过，含 W4/W8 top-8 在单线程和四线程间的结果对照。
- 35B-A3B 专属共享门控和独立 GDN domain 留待后续，未作 35B 模型测试。

## 双 ubatch 与板端恢复

node02 原始基线双 ubatch 在 GDN 与 W8 并发时返回 `NPU job failed/timed out (-5)`。node05 合并版的 `paired_prefill_preserves_recurrence_features_and_decode` 也在 W4 与 GDN 并发时返回 −5。两次运行都没有完成双 ubatch 一致性验证，现有证据无法确定超时根因。

node05 在驱动软复位后的 GEM 回收中报告 `__iommu_dma_unmap` 警告，下一次加载在 domain 15 遇到 `IOVA already mapped`，串行提交对照未进入推理。重启后，单 ubatch 成功完成 32 层加载及 pp512/tg128，输出与 node02 原始基线逐字节相同，内核未再出现相应告警。重启后的运行只用于恢复检查。

## 板端复现

可用独立目录保存各版二进制。在相应版本的仓库根目录执行下列命令，使用空的 Cargo 输出目录避免链接到另一构建的依赖。

```bash
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo build --locked --release --lib
deps=target/release/deps
rustc --edition 2024 -C opt-level=3 llm_generated_docs/qwen35_phase1_20261220/paired.rs \
  -L dependency="$deps" --extern open_rknpu2_lm_infer=target/release/libopen_rknpu2_lm_infer.rlib \
  --extern anyhow="$(echo "$deps"/libanyhow-*.rlib)" \
  --extern serde_json="$(echo "$deps"/libserde_json-*.rlib)" -o pair
python3 scripts/run_board.py --skip-dmc --wait-lock --report run.clock.json -- \
  ./pair "$HOME/.cache/q35-phase1/publish/Qwen3.5-4B-W4A8-Mixed-QQQ-Rot" run 1 512 128 2
```

集群部分节点预置的 `/tmp/rknpu_lowlevel_submit.lock` 为 root 所有。板端运行脚本副本以只读方式打开已有文件并取得独占 flock。保留了[原始运行记录和时钟日志](../evidence/qwen35_phase1_20261220/)。

