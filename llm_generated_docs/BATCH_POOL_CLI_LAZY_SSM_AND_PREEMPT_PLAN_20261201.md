# 并发分页引擎 A1 方案改动计划：CLI 收敛、SSM 懒分配、防抢占抖动与可观测性

## 1. 目标与范围

本计划在当前已完成的分页 KV 池 + 抢占重算 + 泛型 `SsmCheckpointPool` 架构之上，做一轮小范围、高收益的收敛与优化，不改动 `--parallel`（`-np`）的引擎切换机制与 Native C++ ABI：

1. **CLI 与配置收敛（A1 方案）**：删除误导性且单位割裂的 `--prefix-cache-mib`，将并发模式下的 SSM 检查点池统一收口到已有的 `--ctx-checkpoints`（按槽数）；保留 `--kv-pool-tokens`（全 token/slot 数量体系）。
2. **SSM 检查点池按需懒分配**：与 C++ KV `PagePool` 对称，改为启动 0 字节预分配、按需增长到 `--ctx-checkpoints` 上限后稳态复用；`--ctx-checkpoints 0` 时对含 SSM 层的模型彻底跳过无法命中的 KV 封页。
3. **修复紧池高压下的抢占抖动（Thrashing）**：准入检查要求当前剩余块能放下待准入请求的完整已知历史（新请求 prompt 或被抢占请求的已生成历史），消除反复“准入 → 重算 → 缺块再踢”的空转。
4. **保留并增强可观测性**：保留全部 `/health` 与启动报表字段，补充懒分配槽位/字节数、延迟准入计数与抢占日志。

---

## 2. CLI 与配置收敛

### 2.1 参数语义对照

| 序号 | 参数 / 别名 | `--parallel 1`（单槽） | `--parallel > 1`（并发） | 改动说明 |
| --- | --- | --- | --- | --- |
| 1 | `--prefix-cache-mib` | — | **删除** | 彻底移除参数及 `BatchConfig.prefix_cache_bytes` |
| 2 | `--ctx-checkpoints` / `--swa-checkpoints` / `-ctxcp`（env: `LLAMA_ARG_CTX_CHECKPOINTS`） | 默认 `32`，`0` 或负数关闭（不变） | 默认 **`8`**，`0` 或负数关闭；对 Dense 无额外内存开销 | 类型从 `usize` 改为 `Option<usize>`，按 `parallel` 分别取默认值 |
| 3 | `--kv-pool-tokens` | 禁止传入（报错） | 默认 `align_up(ctx_size * parallel, attention_tile)`（不变） | 保持现状 |
| 4 | `--parallel` / `-np` | `1` | `2..=ubatch_size`（不变） | 保持现状 |
| 5 | `--cache-prompt` / `--no-cache-prompt` | 默认 `true` | 默认 `true`（不变） | 保持现状 |

### 2.2 代码改动点

1. **`src/cli.rs`**：
   - 删除 `ModelArgs.prefix_cache_mib`。
   - 将 `ModelArgs.ctx_checkpoints` 改为 `Option<usize>`，移除 `default_value_t = 32`，保留 `visible_alias = "swa-checkpoints"`、`env = "LLAMA_ARG_CTX_CHECKPOINTS"`、`allow_hyphen_values = true`、`value_parser = parse_checkpoint_capacity`、`overrides_with = "ctx_checkpoints"`。
   - 更新 help 文案，明确单槽默认 32、并发默认 8、0 表示禁用 SSM 状态检查点。
   - `ModelArgs::validate_command()`：将 `self.kv_pool_tokens.is_none() && self.prefix_cache_mib.is_none()` 改为仅校验 `self.parallel > 1 || self.kv_pool_tokens.is_none()`。
   - `ModelArgs::options()`：`checkpoints.capacity` 改为 `self.ctx_checkpoints.unwrap_or(if self.parallel > 1 { 8 } else { 32 })`。
   - `ModelArgs::batch_config()`：将 `prefix_cache_bytes` 替换为 `ssm_checkpoints: options.checkpoints.capacity`。
2. **`src/model/batch.rs`**：
   - `BatchConfig` 字段 `pub prefix_cache_bytes: usize` 改为 `pub ssm_checkpoints: usize`。
3. **`src/cli/tune.rs`**：
   - 返回 JSON 中的 `"prefix_cache_bytes"` 替换为 `"ssm_checkpoints": config.ssm_checkpoints`。
4. **`src/model/qwen35/load.rs`**：
   - `SsmCheckpointPool::new(&states[0], batch_config.map_or(0, |b| b.ssm_checkpoints))`。
5. **文档与测试同步**：
   - 更新 `README.md`、`README_zh.md` 中并发章节：去掉 `--prefix-cache-mib`，说明并发模式复用 `--ctx-checkpoints`（默认 `8`，按需分配，`0` 关闭 SSM 检查点）。
   - 更新 `src/cli.rs` 单测（含 `checkpoint_flags_accept_upstream_aliases_and_disable_values` 与 `paged_batch_options_share_serve_and_tune_defaults`）、`src/model/batch/runtime.rs` / `src/model/batch/tests.rs` 中的 `BatchConfig` 构造、`src/model/ling3tiny/cache/tests.rs` 中的 `SsmCheckpointPool::new` 调用，以及 `tests/tools/batch_prefix_sse.py`（`--prefix-cache-mib` 改为 `--ctx-checkpoints`）。

---

## 3. SSM 检查点池按需懒分配与 0 预算行为

### 3.1 `SsmCheckpointPool` 改造（`src/model/batch/ssm_pool.rs`）

当前 `SsmCheckpointPool::new` 会在启动时循环调用 `template.new_checkpoint()` 一次性把所有槽预分配满。改为与 C++ `PagePool` 一致的“懒分配 + 稳态复用”：

1. **结构体字段**：
   ```rust
   pub(in crate::model) struct SsmCheckpointPool<S: SsmState> {
       capacity: usize,
       slot_bytes: usize,
       entries: Vec<Entry<S::Checkpoint>>,
       by_hash: HashMap<BlockHash, usize>,
       lru: VecDeque<usize>,
       recent: VecDeque<Vec<BlockHash>>,
       copies: u64,
       swaps: u64,
       captures: u64,
       evictions: u64,
       skipped: u64,
   }
   ```
2. **构造**：
   - `pub(in crate::model) fn new(template: &S, capacity: usize) -> Result<Self>`
   - 记录 `capacity` 和 `slot_bytes = template.checkpoint_bytes()`；仅对 `entries` / `by_hash` / `lru` 预留元数据容量（`Vec::with_capacity(capacity)`），**不调用 `template.new_checkpoint()`**，启动 SSM 检查点物理内存为 0。
   - `enabled(&self)` 改为 `self.capacity > 0`。
3. **捕获时的槽位选择顺序（关键）**：
   - 先查 `by_hash` 命中则仅更新 `shared |= ...` 与 `touch(id, false)` 返回。
   - 查找可复用槽的优先级必须保证**先复用已有空槽和旧的未共享 decode 槽，再懒分配新槽，最后才 LRU 淘汰已占用槽**：
     1. 若存在 `previous_decode` 对应的槽且 `!entry.shared` → 原地 `copy_into_checkpoint` 覆写该槽（与现有逻辑一致，避免单路长 decode 把 `capacity` 个槽全占满）；
     2. 否则若 `lru` 中存在空槽（`entry.hash.is_none()`，即被 zero-copy `swap_checkpoint` 腾出的槽）→ 原地 `copy_into_checkpoint` 复用该槽；
     3. 否则若 `self.entries.len() < self.capacity` → 调用 `state.new_checkpoint()?` 懒分配并直接完成首次捕获（单次拷贝，无需再调 `copy_into_checkpoint`），分配 `id = self.entries.len()` 并加入 `entries` / `by_hash` / `lru`；
     4. 否则（池已达到 `capacity` 且无空槽）→ 按既有优先级从 `lru` 选择淘汰对象（非共享条目 → 非祖先共享条目；若全是当前路径祖先则 `skipped += 1` 返回）。
   - 注意：走第 3 步 `state.new_checkpoint()?` 失败时，不要 push 进 `entries`，直接返回错误。

### 3.2 `--ctx-checkpoints 0` 时跳过 SSM 模型的无效 KV 封页

当前 `Checkpoints::enabled()` 在 Dense（`()`）与 0 槽 `SsmCheckpointPool` 上都返回 `false`，导致 Qwen3.5 在 0 槽时仍会执行 `seal_page` 并留下永远无法命中的 `cached_blocks`。

- 在 `src/model/batch/runtime.rs` 的 `Checkpoints<S>` trait 新增方法：
  ```rust
  fn allows_kv_caching(&self) -> bool {
      self.enabled()
  }
  ```
- 对 Dense 的 `impl<S> Checkpoints<S> for ()` 重写：
  ```rust
  fn allows_kv_caching(&self) -> bool {
      true
  }
  ```
- 在 `SeqPool::probe()` 与 `SeqPool::admit()` 中统一使用 `let cache_active = enabled && self.checkpoints.allows_kv_caching();` 控制是否计算哈希、查询 KV 命中和创建 `CachePath`。
- 效果：
  - Dense：不受影响，只要 `cache_prompt` 为真就正常封页与复用 KV。
  - Qwen3.5 且 `--ctx-checkpoints > 0`：正常封页与复用 KV + SSM。
  - Qwen3.5 且 `--ctx-checkpoints 0`：不分配检查点、不做无效 KV 封页（`blocks_sealed == 0`、`cached_blocks == 0`）。
  - 同步更新 `tests/tools/batch_prefix_sse.py` 中 `zero_checkpoint_budget` 的断言（从 `blocks_sealed == 1` 改为 `blocks_sealed == 0`，并核对 `allocated_slots == 0`）。

---

## 4. 修复紧池高压下的抢占抖动（Thrashing）

### 4.1 问题根因

在池容量紧张（如 1024 tokens = 8 块、4 条 232-token 请求各 decode 48 步、每条最终需 3 块）的场景下：
- 2 条请求被抢占后，留在槽内的 2 条请求占 6 块，池剩 2 块；
- 下一个 tick，活跃 decode 不需新块，`available == 2`，而当前 `preview_admit` 只检查“未活跃命中块 + **1 个**首块”（`1 <= 2`）；
- `admit_new()` 立刻把已知历史已有 257+ token（必然需要 3 块）的 `Resumed` 请求重新准入，重算完 256 token 吃光 2 块后，在第 257 token 处再次缺块被踢，形成循环空转（此前 4 轮压测发生 28 次抢占、6620 行重算，有效 prefill 仅 3712 行）。

### 4.2 修复方案

把“**准入放行门槛（容纳完整已知历史所需块数）**”与“**`model.admit()` 当下立即消耗的块数**”显式分开，既防抖动又保持 `available` 记账精确：

1. **扩展 `AdmitPreview`（`src/model/batch.rs`）**：
   ```rust
   #[derive(Clone, Copy, Debug)]
   pub struct AdmitPreview {
       pub hit_pages: usize,
       /// 放行门槛：激活未活跃命中块 + 容纳 rows 全部已知历史所需的私有块数（至少 1）。
       pub required_blocks: usize,
       /// model.admit() 调用瞬间会立即从 free_blocks 扣除的块数（未活跃命中块 + 1 个初始私有块）。
       pub immediate_blocks: usize,
   }
   ```
2. **计算公式（`src/model/batch/kv_pool.rs` 与 `runtime.rs`）**：
   - `unref_hits = hits.iter().filter(|&&id| self.blocks[id].refs == 0).count()`
   - `immediate_blocks = unref_hits + 1`（原 `admission_cost(&hits)`，继续供 `SeqPool::admit()` 内部校验）
   - `private_for_history = rows.len().div_ceil(self.tile).saturating_sub(hits.len()).max(1)`
   - `required_blocks = unref_hits + private_for_history`
3. **调度器 `admit_new()` 防超额与防抖动（`src/engine/batch/scheduler.rs`）**：
   ```rust
   let mut admit_headroom = *available;
   while *remaining > 0 && admit_headroom > 0 && self.active.iter().any(Option::is_none) {
       let Some(index) = self.waiting.iter().position(|w| !w.outbox().blocked()) else {
           break;
       };
       // ... 计算 rows, preview ...
       if preview.required_blocks > admit_headroom {
           self.metrics.admit_deferred_kv += 1;
           break;
       }
       let Some(admitted) = self.model.admit(&rows, enabled)? else {
           break;
       };
       // waiting.admit 成功分支：
       *available -= preview.immediate_blocks;
       admit_headroom -= preview.required_blocks;
       self.metrics.tokens.cached += hits as u64;
       self.plan_slot(slot, remaining, available, plan);
       admit_headroom = admit_headroom.min(*available);
   }
   ```
   - **队头不跳过（保持 `break`）**：防止大请求或 `Resumed` 请求被后续小请求饿死。
   - **账本不变量**：
     - `*available` 始终严格等于 `model.kv_free_blocks() - 本步后续 reserve 待分配块数`，不会多扣；
     - `admit_headroom` 扣掉的是已放行请求的完整历史承诺块数，防止同 tick 连续放行多个总历史超池的请求；
     - 当 `waiting.admit` 返回 `Err(outbox)`（采样参数非法）时，调用 `self.model.release(seq)?`，既不扣 `*available` 也不扣 `admit_headroom`。
   - **单请求无死锁保证**：`Sender::send` 保证 `prompt_tokens < kv_pool_tokens` 且有效生成后 `input.tokens.len() < kv_pool_tokens`，因此池清空时 `rows.len().div_ceil(tile) <= total_blocks` 必然满足，不会饿死。

---

## 5. 可观测性保留与增强要求

并发分页 + 抢占 + 双池（KV + SSM）的状态维度较多，本次改动**不得删减任何现有可观测指标**，并补充以下信息：

### 5.1 启动报表（`src/model/batch.rs::report()`）

| 序号 | 输出项 | 要求 |
| --- | --- | --- |
| 1 | 已有全部条目 | 保留 `slots`、总 KV、KV CPU 元数据、活跃 `recurrent state`、逐 slot 明细、逐 IOMMU domain 的权重/workspace/IOVA headroom 与 `KV pool capacity / allocated / slot tails` |
| 2 | 逻辑 KV 池摘要 | 明确打印 `kv_pool_tokens`、`total_blocks`、`page_size` 与各 domain 累计最大 KV 池容量（`capacity_bytes` 之和），标明按需分配（lazy） |
| 3 | SSM 检查点池摘要 | 若 `batch_prefix.ssm_pool` 存在，打印 `SSM checkpoint pool: capacity={total_slots} slots ({slot_bytes} B/slot, max={capacity_bytes} B, allocated={allocated_slots}, lazy)` |

### 5.2 `/health` JSON 契约（`src/engine.rs`、`src/engine/batch/scheduler.rs`、`src/model/batch/ssm_pool.rs`）

| 序号 | 路径 | 保留字段 | 新增/更新字段 |
| --- | --- | --- | --- |
| 1 | `batch` | `parallel`, `active`, `blocked`, `waiting`, `terminal`, `preemptions`, `recomputed_rows`, `steps`, `prefill_rows`, `cached_rows`, `decode_rows`, `prefill_step_ms`, `decode_step_ms`, `mixed_step_ms`, `vision_ms`, `last_step`, `slot_refills`, `slot_refill_ms`, `slot_refill_max_ms` | 新增 `admit_deferred_kv`（因剩余 KV 块不足以容纳队头完整已知历史而延后准入的次数） |
| 2 | `batch_prefix` | `kv_pool_tokens`, `page_size`, `total_blocks`, `free_blocks`, `active_blocks`, `cached_blocks`, `hits`, `misses`, `blocks_sealed`, `block_evictions` | 全部保持不变 |
| 3 | `batch_prefix.ssm_pool` | `total_slots`（保持字段名表示配置上限 `capacity`）, `cached_slots`, `hits`, `zero_copy_hits`, `copy_hits`, `captures`, `evictions`, `capture_skipped_budget` | 新增 `allocated_slots`（当前已懒分配槽数）、`slot_bytes`（单槽字节数）、`allocated_bytes`（`allocated_slots * slot_bytes`）、`capacity_bytes`（`total_slots * slot_bytes`） |
| 4 | 顶层资源字段 | `kv_pools`（每 domain 的 `max_pages` / `allocated_pages` / `free_pages` / `allocated_bytes` / `capacity_bytes` / `iommu_domain_id`）, `kv_payload_bytes`, `rss_kib`, `peak_rss_kib`, `slot_reset` | 全部保持不变 |

### 5.3 运行期结构化日志（`tracing`）

- 保留 `request.rs` 中 `batch generation finished` 的全量日志。
- 在 `Scheduler::preempt()`（`src/engine/batch/scheduler.rs`）中增加 `tracing::info!`：记录被抢占请求的 `request_id`、`slot`、`position`、`is_prefill`、`free_blocks_before`、`free_blocks_after`、`active_after`、`waiting_after`，便于定位高压抢占链路。
- 注意：`preempt()` 释放前先读一次 `free_blocks_before = self.model.kv_free_blocks()`，释放后再读 `free_blocks_after`，可以直接从日志看出某次抢占是否因为释放了纯共享页而未腾出物理块。

---

## 6. 工作区清理

- 删除仓库根目录遗留的 0 字节乱码未跟踪文件（`git status` 显示为 `?? "\001\300bq@X\211a"`），确保 `git status` 干净。

---

## 7. 验证与板端验收清单

所有编译与运行测试通过 `remoterun` 在 RK3588 板端执行：

| 序号 | 验证项 | 验收标准 |
| --- | --- | --- |
| 1 | Clippy 与全量单测 | `cargo clippy --release --all-targets`（含各 model feature）零警告；`cargo test --lib` 全绿 |
| 2 | CLI 单元测试 | `--ctx-checkpoints` / `-ctxcp` / `--swa-checkpoints` / `LLAMA_ARG_CTX_CHECKPOINTS` 在 `-np 1`（默认 32）和 `-np > 1`（默认 8）及 `0`/`-1` 下全部通过；传入旧参数 `--prefix-cache-mib` 报错 |
| 3 | `SsmCheckpointPool` 单测 | 覆盖：启动 `allocated_slots == 0` → 首次 capture 懒分配（不二次拷贝）→ zero-copy swap 腾空后下次 capture 优先复用空槽不涨 `allocated_slots` → `previous_decode` 原地覆写不涨 `allocated_slots` → 达到 `capacity` 后按优先级 LRU 淘汰 → `capacity == 0` 不分配不封页 |
| 4 | 调度器防抖动单测（`src/engine/batch/tests.rs`） | 构造紧池场景（如 pool=8 块、4 条需 3 块的请求），验证：仅触发预期最少抢占次数（不再反复准入-重算-再踢），`admit_deferred_kv > 0`，`recomputed_rows` 显著低于抖动前基线，且不饿死队头大请求 |
| 5 | Qwen3-4B Dense & Qwen3.5-4B 板端 SSE 回归（`tests/tools/batch_prefix_sse.py`） | 全部子项通过；与 `results/paged_pool_refactor_20261201/{dense,shared-ssm-hybrid}.json` 对比：`pressure` 阶段 4 轮总 `preemptions` 从 `28` 明显下降（预期 ~`8`），`recomputed_rows` 从 `6620` 明显下降（预期 ~`2048`），`admit_deferred_kv > 0`；Qwen3.5 启动后空闲状态 `ssm_pool.allocated_slots == 0`，跑完 `forks`/`history` 后 `0 < allocated_slots <= total_slots`；`--ctx-checkpoints 0` 时 `blocks_sealed == 0` 且 `allocated_slots == 0`；全部 IOMMU domain 无页泄漏且 RSS 稳定 |
| 6 | Ling3Tiny 检查点回归 | `model::ling3tiny::cache::tests::ling_prefix_restore_matches_replay_and_preserves_kda_convolution_and_mla` 通过 |
