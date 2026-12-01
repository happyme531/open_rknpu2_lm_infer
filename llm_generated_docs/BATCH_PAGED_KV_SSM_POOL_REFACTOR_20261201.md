# 并发推理引擎 Paged KV 块池、抢占重算与 SSM 检查点池重构指南

本文档用于指导并发推理引擎（`--parallel > 1`）的整体重构：以接近 nano-vllm / vLLM V1 的统一块池架构替换当前的悲观配额预留、跨语言双头记账和停放槽机制，在提升并发利用率与前缀命中能力的同时显著精简代码量。

## 1. 重构边界与阶段划分

本次重构直接移除以下两项机制，不保留兼容分支：

1. **并发模式非池化连续 KV 分支（`kv_pool_tokens == 0` / `Reserved`）**：`--parallel > 1` 强制走分页共享 KV 池，清除并发路径中所有 `if self.pooled()` / `kv_pool_tokens == 0` 分支。单请求引擎（`--parallel 1`）保持不变。
2. **非页对齐的停放槽续聊机制（`retained`）**：统一走整页对齐前缀复用（对标 vLLM V1 `mamba_cache_mode="align"`），移除 `SeqPool::retained`、`try_admit_retained`、`release_retained`、`reset_retained`、`retained_host_bytes` 与 C++ `set_active`。

实施分为两个顺序推进、无返工的阶段：

| 序号 | 阶段 | 交付内容 |
| ---: | --- | --- |
| 1 | 阶段 1 | CLI 参数收敛；Native C++ 简化为单页自包含 `AttentionPage`；Rust 落地 `KvBlockManager`（块级链式哈希 + LRU）与收口后的 `BatchModel`；Scheduler 改为乐观按步借页 + LIFO 抢占重算 + 单步多 prefill；Dense 与 Qwen3.5 切到新 KV 底座。 |
| 2 | 阶段 2 | Rust 落地预分配 `SsmCheckpointPool`（执行槽保留原位可写 `LayerState`，仅池化轻量检查点缓冲并通过 `std::mem::swap` 实现独占零拷贝恢复），接入同一套块级哈希索引，并在 decode 跨页边界自动更新检查点以覆盖多轮续聊。 |

---

## 2. CLI 与请求校验收敛规范

涉及文件：[src/cli.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/cli.rs)、[src/model/batch.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/model/batch.rs)、[src/cli/tune.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/cli/tune.rs)、[src/engine/batch/mod.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/engine/batch/mod.rs)。

| 序号 | 参数 | 新行为与默认值 | 校验与说明 |
| ---: | --- | --- | --- |
| 1 | `--parallel` / `-np` | 默认 `1`。`>1` 强制进入分页连续批处理（仅 `serve` 与文本 `tune`）。 | `2 <= parallel <= ubatch-size <= 256`；要求 `prefill-ubatches=1`、`spec-type=none`。 |
| 2 | `--ctx-size` / `-c` | 默认 `4096`。并发模式下表示**单请求最大上下文上限**。 | `> 0`。 |
| 3 | `--kv-pool-tokens` | 改为 `Option<usize>`。并发模式未指定时自动推导为 `ctx_size.saturating_mul(parallel).next_multiple_of(attention_tile)`。 | 仅允许 `parallel > 1` 时指定；显式传 `0` 报错；显式传正数须为 `attention_tile` 的整数倍且 `<= i32::MAX`。`tune --parallel > 1` 共用同一 `BatchConfig`。 |
| 4 | `--attention-tile` | `Option<usize>`。`parallel > 1` 默认 `128`（仅允许 `128 \| 256 \| 512`）；`parallel == 1` 默认 `512`（允许 `256..=4096`，禁止 `128`）。 | 并发模式下统一作为物理页长与前缀对齐粒度。 |
| 5 | `--cache-prompt` / `--no-cache-prompt` 与请求体 `cache_prompt` | 默认 `true`。并发模式跨请求前缀缓存的**唯一功能开关**。 | 关闭时跳过查表命中与写缓存，但仍走 Paged KV 池分配。 |
| 6 | `--prefix-cache-mib` | 改为 `Option<usize>`，并发模式默认 `256`（单请求模式不允许显式传入）。 | **仅控制 Hybrid/SSM 模型（Qwen3.5）的 `SsmCheckpointPool` 额外检查点槽主机预算**（Dense 无需主机预算，由 KV 池自然界定）。设为 `0` 时额外检查点池为空。 |
| 7 | `--ctx-checkpoints` / `--checkpoint-min-step` | 仅单槽引擎使用。 | 保持单槽行为；CLI help 注明仅适用于 `--parallel 1`。 |

请求长度校验与有效上限：
- 保留共用入口 [src/engine.rs:354](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/engine.rs#L354) 的 `validate_request_tokens`（校验 `prompt_tokens + max_tokens <= context`）。
- 移除 [src/engine/batch/mod.rs:63](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/engine/batch/mod.rs#L63) 中按 `prompt_tokens + max_tokens <= kv_pool_tokens` 拒绝请求的逻辑，改为仅校验 `prompt_tokens < kv_pool_tokens`。
- 当用户显式配置了 `kv_pool_tokens < context` 时，入槽时将请求的有效生成上限封顶为 `max_tokens.min(kv_pool_tokens - prompt_len)`，触发时沿用 [src/engine/generated_text.rs:37](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/engine/generated_text.rs#L37) 的 `finish_reason = "length"` 正常结束 SSE 流；这样单条请求永远不会因池上限中途报错，并发抢占仅在多请求竞争池容量时触发。

---

## 3. Native C++ 接口简化（`native/rk_npu_matmul`）

涉及文件：
- [native/rk_npu_matmul/include/rk_npu_attention_f16.h](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/native/rk_npu_matmul/include/rk_npu_attention_f16.h)
- [native/rk_npu_matmul/src/rk_npu_attention_f16_internal.h](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/native/rk_npu_matmul/src/rk_npu_attention_f16_internal.h)
- [native/rk_npu_matmul/src/rk_npu_attention_f16_cache.cpp](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/native/rk_npu_matmul/src/rk_npu_attention_f16_cache.cpp)
- [native/rk_npu_matmul/src/rk_npu_attention_f16.cpp](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/native/rk_npu_matmul/src/rk_npu_attention_f16.cpp)

### 3.1 删除的旧接口与跨语言记账

- 删除公开类型与函数：`rk_npu_attention_f16_prefix`、`rk_npu_attention_f16_prefix_capture`、`rk_npu_attention_f16_prefix_free`、`rk_npu_attention_f16_prefix_restore`、`rk_npu_attention_f16_cache_set_active`、`rk_npu_attention_f16_host_bytes`、`rk_npu_attention_f16_cache_host_bytes`。
- 删除内部字段：`Buffer::cache_references`、`Buffer::active_references`、`PagePool::cache_pages`、`PagePool::active_pages`、`PagePool::active_page_references`、`PagePool::account()`、`Cache::active`、`Cache::set_active()`。`Cache::release_pages(keep)` 简化为直接 `pages.resize(keep)`。
- `rk_npu_attention_f16_pool_info` 精简为：
  ```c
  typedef struct {
      uint64_t max_pages, allocated_pages, free_pages, allocated_bytes, page_bytes;
  } rk_npu_attention_f16_pool_info;
  ```

### 3.2 新增的单页不可变句柄 API

```c
typedef struct rk_npu_attention_f16_page rk_npu_attention_f16_page;

/* 将 cache 中已填满的第 page_index 页封口为不可变页句柄（零设备内存拷贝）。
 * 要求 cache->length >= (page_index + 1) * cfg.kv_tile。 */
int rk_npu_attention_f16_page_seal(rk_npu_attention_f16_cache* cache,
    int page_index, rk_npu_attention_f16_page** out);

void rk_npu_attention_f16_page_free(rk_npu_attention_f16_page* page);

/* 向空 paged cache（length == 0）一次性挂接 count 个按序排列的已封口页句柄。
 * 挂接后 cache->length = cache->capacity = count * cfg.kv_tile。 */
int rk_npu_attention_f16_cache_attach_pages(rk_npu_attention_f16_cache* cache,
    const rk_npu_attention_f16_page* const* pages, int count);
```

### 3.3 单页自包含 LUT 元数据（完整保存本页全部 32-token stripe）

内部结构定义：
```cpp
struct rk_npu_attention_f16_page {
    std::shared_ptr<rknpu2_matmul_open::attention::PagePool> pool;
    std::shared_ptr<rknpu2_matmul_open::attention::Buffer> buffer;
    // 保存本页全部 stripes = kv_tile / 32 个 32-token 累计值（128 页长仅 4 个 stripe ≈ 16 KB）
    std::vector<float> value_prefix;            // lut_exp 为真时大小 = stripes * h * value_dim
    std::vector<uint16_t> value_absmax_prefix;  // 大小 = stripes * h
    bool lut_exp;
};
```

索引对应关系（对齐 [rk_npu_attention_f16_cache.cpp:371](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/native/rk_npu_matmul/src/rk_npu_attention_f16_cache.cpp#L371) 与 [L418](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/native/rk_npu_matmul/src/rk_npu_attention_f16_cache.cpp#L418)）：
- `Cache::value_prefix` 与 `value_absmax_prefix` 的第 `0` 槽固定为全 `0`（对应长度 0），第 `k` 槽对应前 `32 * k` 个 token 的累计值。
- 令 `stripes = cfg.kv_tile / 32`。第 `page_index` 页覆盖的连续 stripe 区间为 `first_stripe = page_index * stripes + 1`，共 `stripes` 条：
  - `page_seal(cache, page_index, &out)`：保留 `cache->pages[page_index]` 的 `shared_ptr`，直接按连续区间拷贝这 `stripes` 条 `value_absmax_prefix` 与（若 `lut_exp`）`value_prefix`。
  - `cache_attach_pages(cache, pages, count)`：
    1. 校验所有 `pages[b]` 属于同一 `pool` 且 `lut_exp` 一致，`cache->length == 0` 且 `!cache->poisoned`。
    2. 分配目标 `pages`、`value_absmax_prefix`（`(count * stripes + 1) * h`，索引 0 置 0）与（若 `lut_exp`）`value_prefix`（索引 0 置 0）。
    3. 对 `b in 0..count`，直接 `std::copy_n` 将 `pages[b]` 的 `stripes` 条累计值填入 `b * stripes + 1` 起始的连续槽位。
    4. 将 `pages[count - 1]` 末尾一条 stripe 复制到 `cache->value_absmax` 与 `cache->value_total`。
    5. 更新 `cache->blocks = count`、`cache->length = cache->capacity = count * cfg.kv_tile`、`++cache->generation`、`++cache->epoch`、`cache->dirty_append = false`、`cache->tail.epoch = ~uint64_t(0)`。
- 这样既消除了旧 `AttentionPrefix` 随历史长度线性增长的 O(L) 反复拷贝，又完整保留了 native 公开接口的历史位置查询与释放外部句柄后页内 `truncate()` 的数值语义。

Rust 包装层（[src/npu/attention.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/npu/attention.rs)、[src/npu.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/npu.rs)）：
- 用 `AttentionPage` 替换 `AttentionPrefix`，提供 `seal_page(&self, page_index: usize) -> Result<AttentionPage>` 与 `attach_pages(&self, pages: &[&AttentionPage]) -> Result<()>`。
- 删除 `reserved_attention`、`reserve_tail`、`set_batch_active`、`capture_prefix`、`restore_prefix`、`prefix_metadata_bytes`、`retained_host_bytes`、`Attention::reset_batch`（并发路径统一调用 `Attention::reset()`）。

---

## 4. Rust 核心模块设计（封装在 `model/batch` 侧）

所有物理块表、页索引、逐层挂接与回滚、以及 SSM 检查点管理均收拢在 `src/model/batch/` 下，对 `Scheduler` 隐藏模型细节。

### 4.1 链式块哈希（`BlockHash`）

复用已有依赖 `sha2 = "0.10"`，纯内容哈希（不引入额外依赖）：

```rust
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct BlockHash(pub [u8; 32]);

/// SHA-256(parent_hash_or_zeros || page_size(u64 LE) || rows[0..page_size])
/// 每行编码 token(u32 LE) + position([usize; 3] 按 u64 LE) + image 标记(0 或 1 + sha256 + offset)。
pub fn hash_page(parent: Option<BlockHash>, rows: &[RowIdentity]) -> BlockHash
```

区分两个长度上限：
- **前缀命中上限**：`max_hit_pages = rows.len().saturating_sub(1) / page_size`（至少留 1 个 token 参与前向以产出首行 logits）。
- **整页发布上限**：`max_publish_pages = rows.len() / page_size`（prompt 恰好结束在满页边界时，本轮必须算末行 logits，但算完后该满页即可发布供后续更长续聊命中）。

### 4.2 `KvBlockManager`（逻辑块与设备页唯一真相源）

新增 `src/model/batch/kv_pool.rs`：

```rust
pub type BlockId = usize;

struct Block {
    ref_cnt: usize,
    state: BlockState,
}

enum BlockState {
    /// 未绑定物理页，立即可用
    Free,
    /// 被单个活跃序列独占的未封口私有页（物理页由该序列各层 Attention 持有）
    Private,
    /// 已封口不可变满页（全模型所有全注意力层该页的 AttentionPage 集合）
    Sealed {
        hash: BlockHash,
        pages: Vec<AttentionPage>,
    },
}

pub struct KvBlockManager {
    page_size: usize,
    total_blocks: usize,
    blocks: Vec<Block>,
    hash_to_block: HashMap<BlockHash, BlockId>,
    /// 所有 ref_cnt == 0 的块：Free 块在队头优先分配，降为 0 的 Sealed 块在队尾按 LRU 淘汰
    free_queue: VecDeque<BlockId>,
    metrics: KvBlockMetrics,
}
```

#### 核心不变式与操作规则

1. **物理页守恒**：
   - `Free` 占 0 物理页，`Private` 占 1 物理页，`Sealed` 占 1 物理页（由 `Sealed::pages` 与所有引用它的活跃 `Cache` 通过 `shared_ptr` 共同持有）。
   - `blocks.len() == total_blocks`，且 C++ 每个 IOMMU domain 的 `PagePool` 容量恰为 `total_blocks × 该域全注意力层数`，因此始终满足 `C++ 活跃物理页 <= count(Private) + count(Sealed) <= total_blocks`。
2. **淘汰先于借页**：
   - `allocate_private()` 从 `free_queue` 队头弹出块时，若原状态为 `Sealed { hash, pages }`，必须先从 `hash_to_block` 移除 `hash` 并**立即 `drop(pages)`**（让 `shared_ptr<Buffer>` 归零回到 C++ `PagePool::free`），再置为 `Private`（`ref_cnt = 1`）。
3. **释放先于还块**：
   - 释放序列时，先调用该槽位所有全注意力层的 `Attention::reset()` 释放 cache 引用，再调用 `release_blocks(&block_table)`：`Private` 置 `Free` 放 `free_queue` 队头；`Sealed` 递减 `ref_cnt`，归零后放 `free_queue` 队尾保留为热缓存。
4. **并发重复封页**：
   - Dense 按内容索引满页，后到的重复页保持私有。Hybrid 在抓拍时封存当前执行槽自己的满页，检查点保存整条物理页表的弱引用。两条冷路径在相同 token 上采用不同分块时，可以各自保留对应的 KV。
5. **精确准入净消耗估算（避免热缓存块重复计账）**：
   - `preview_admit(hit_blocks: &[BlockId]) -> usize` 计算本次准入实际从 `free_queue` 净消耗的块数：
     ```rust
     // 已被其他活跃请求持有的共享块（ref_cnt > 0）增量成本为 0；
     // 仅当前处于 free_queue 的热缓存命中块（ref_cnt == 0）会从空闲队列摘出；
     // 外加 1 个初始 Private 块供首个后缀 token 使用。
     let activated_from_free = hit_blocks.iter().filter(|&&id| self.blocks[id].ref_cnt == 0).count();
     activated_from_free + 1
     ```
   - 准入成功时**立即**对 `hit_blocks` 执行 `ref_cnt += 1`（摘离 `free_queue`）并分配这 1 个初始 `Private` 块挂入该序列的 `block_table`（此时 `block_table.len() == hit_pages + 1`）。这样同一轮循环内后续检查 `free_blocks()` 看到的一定是扣减后的真实余量，绝不会超卖。
6. **原生借页失败的逐层回滚**：
   - `execute_step` 为本步各 span 补充额外 `Private` 块并调用 C++ `Attention::reserve(end)` 时，保留 [src/model/batch.rs:752](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/model/batch.rs#L752) 的逐层回滚模式：若某层 `reserve` 因 IOMMU/内存分配失败，对本步此前已 `reserve` 的层执行 `Attention::trim_reservation()`，同时将本步新分配的逻辑 `Private` 块退回 `KvBlockManager`，仅以 `StepError::Reservation(seq, err)` 隔离 retire 出错序列；仅当模型前向已部分执行或回滚失败时才 poison worker。

### 4.3 `SsmCheckpointPool`（阶段 2，共享循环状态检查点池）

块索引、预算、LRU 和恢复策略统一位于 `src/model/batch/ssm_pool.rs`。`SsmState` 提供每个模型的缓冲类型、字节数、预分配、复制与交换操作。Qwen3.5 的适配器保存 GDN、卷积和 RoPE 游标，Ling3Tiny 的适配器保存 KDA、Q/K/V 三组卷积和序列位置。并发推理接入还需要对应的分页注意力和批前向。Qwen3.5 的执行槽保留可写 `LayerState`，检查点只保存已提交的循环状态。`forward_spans` 仍直接访问执行槽。

```rust
struct Entry<B> {
    buffer: B,
    hash: Option<BlockHash>,
    shared: bool,
}

struct SsmCheckpointPool<S: SsmState> {
    entries: Vec<Entry<S::Checkpoint>>,
    by_hash: HashMap<BlockHash, usize>,
    lru: VecDeque<usize>,
    recent: VecDeque<Vec<BlockHash>>,
    // 命中、抓拍、淘汰计数
}
```

#### 核心机制

1. **预算直白且零堆分配**：
   - 单条目大小 `single_checkpoint_bytes = sum(canonical_bytes + conv_bytes)`（Qwen3.5-4B 约 50.25 MiB）。
   - 启动时一次性预分配 `prefix_cache_bytes / single_checkpoint_bytes` 个条目；`--prefix-cache-mib 0` 时 `entries` 为空，天然不占额外内存且跳过抓拍。
2. **独占恢复 `std::mem::swap` 零拷贝 + 共享恢复 `clone_from`**：
   - `SsmState::copy_into_checkpoint` 抓拍，`copy_from_checkpoint` 从共享条目恢复，`swap_checkpoint` 消费独占条目。Qwen3.5 和 Ling3Tiny 的具体缓冲布局分别见 [GDN 适配器](../src/model/qwen35/recurrent_checkpoint.rs) 与 [KDA 适配器](../src/model/ling3tiny/cache.rs)。
   - **独占恢复快路径**（命中条目 `!entry.shared`）：注销该 `hash`，逐层将执行槽 `LayerState` 与 `entry` 的底层 `state`、`conv` 缓冲直接 `std::mem::swap`（O(1) 指针交换，省去 ~50 MiB 拷贝），换回的空闲缓冲放回 `lru` 队头。
   - **共享恢复路径**（`entry.shared == true`）：保留缓存条目在 `hash_to_entry` 并刷新到 `lru` 队尾，从 `entry` 原位 `copy_from_checkpoint` 到执行槽 `LayerState`（零堆分配）。
3. **Hybrid 前缀匹配**：
   - 在 `max_hit_pages` 范围内从后往前查内容哈希，选择整条 KV 页表仍然有效的最深检查点。归还页号再次分配时获得新的身份，旧检查点不能挂接新页。
4. **三类抓拍时机（分叉点 + Prompt 尾页 + Decode 跨页）**：
   - **分叉点（`shared = true`）**：用本次 prompt 的 `hashes` 对比 `recent_hashes` 与 `hash_to_entry`，找最深公共页边界 `branch_page`（若尚未缓存，返回 `next_capture_at = (branch_page + 1) * page_size` 让调度器在该步截短 prefill span 到页边界）。
   - **Prompt 尾页（`shared = false`）**：按发布上限 `max_publish_pages = prompt_len / page_size` 定位最后一个完整页（包含 prompt 恰好结束在满页边界的情形），到达时抓拍。
   - **Decode 跨页边界（`shared = false`）**：decode 推进后若恰好满足 `position % page_size == 0` 且开启缓存，调用 `copy_into_checkpoint` 更新检查点（优先复用该请求此前留下的上一张 decode 尾页条目，避免长输出冲刷缓存池）。每生成 128 token 仅执行一次预分配拷贝（~5–8 ms / ~15 s），即可让下一轮对话命中到最后一张满页。
   - **淘汰优先级**：`lru` 淘汰时优先选空条目，其次 `shared == false` 最老条目，最后才淘汰 `shared == true` 条目（且保护当前请求路径上的 `shared == true` 祖先不被本次抓拍顶掉；若无槽可替则跳过抓拍并计入 `capture_skipped_budget`）。

### 4.4 收口后的 `BatchModel` Trait（[src/model/batch.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/model/batch.rs)）

将 `KvBlockManager`、槽位表、逐层挂接与回滚封装在 `model/batch` 侧（如 `BatchRuntime` 组合体），Dense 与 Qwen3.5 只需提供层 KV 与可选 SSM 钩子，避免重复转发样板。调度器通过 `BatchModel` 完成准入、执行与释放。

```rust
pub struct AdmitPreview {
    pub hit_pages: usize,
    pub required_blocks: usize,
    pub immediate_blocks: usize,
}

pub struct AdmittedSlot {
    pub seq: SeqId,
    pub cached_tokens: usize,
    pub next_capture_at: Option<usize>,
}

pub trait BatchModel {
    fn info(&self) -> &ModelInfo;
    fn capabilities(&self) -> BatchCapabilities;
    fn kv_free_blocks(&self) -> usize;

    /// 每次进入等待队列，首次需要查表时准备一次。关闭缓存时只需输入长度。
    fn prepare_admission(&self, input: &PreparedInput, cache_enabled: bool) -> AdmissionInput;
    fn preview_admit(&self, input: &AdmissionInput) -> AdmitPreview;

    /// 已回滚的错误拒绝该请求。槽位无法复原时返回 worker 错误。
    fn admit(&mut self, input: &AdmissionInput) -> Result<Option<AdmittedSlot>, AdmitError>;

    /// 计算给定活跃 span 列表执行本步还需新分配的私有块总数（不含已分配块）。
    fn step_blocks_needed(&self, spans: &[(SeqId, usize)]) -> usize;

    /// 一步完成：布局校验、补充私有块与 native reserve（失败时逐层回滚隔离单序列）、
    /// 执行前向、封口新满页与抓拍 SSM 检查点，并在 StepOutput 中附带各槽更新后的 next_capture_at。
    fn execute_step(&mut self, spans: &[Span<'_>]) -> StepResult<StepOutput<'_>>;

    /// 释放执行槽：Attention::reset() -> KvBlockManager::release_blocks() -> 重置槽状态。
    fn release(&mut self, seq: SeqId) -> Result<()>;

    fn stats(&self) -> Value;
}
```

说明：
- `Span` 增加一个轻量标志 `pub cache_enabled: bool`（或由 `admit` 记在槽位状态中），`execute_step` 根据槽位记录的 `rows`/`tokens` 与 `cache_enabled` 在步后自动封口满页和抓拍 SSM，`Scheduler` 完全不需要感知 GDN/SSM 或手动串接多个低层原语。
- `BatchCapabilities` 包含 `max_slots`、`max_rows`、`max_span_rows`、`page_size`、`kv_pool_tokens`。

---

## 5. Scheduler 乐观调度与 LIFO 抢占重算

涉及文件：[src/engine/batch/scheduler.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/engine/batch/scheduler.rs)、[src/engine/batch/request.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/engine/batch/request.rs)、[src/engine/batch/output.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/engine/batch/output.rs)。

### 5.1 单份 Token 历史的 `Request` 模型

在 [src/engine/batch/request.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/engine/batch/request.rs) 中精简请求状态：
- 仅维护**一份**线性历史：`tokens: Vec<u32>`（初始为 prompt）、`positions: Vec<[usize; 3]>`、`prompt_len: usize`（固定不变，用于最终 `usage.prompt_tokens`）、`position: usize`（已送入模型执行的游标）、`next_capture_at: Option<usize>`。
- 去掉分离的 `consumed` 与 `pending` 字段：
  - `is_prefill(&self)` 等价于 `self.position + 1 < self.tokens.len() || (self.position < self.tokens.len() && self.output.generated() == 0)`——更直观地：用 `is_decode_ready = self.position + 1 == self.tokens.len() && self.output.generated() > 0` 区分“常规单 token decode”与“prefill / 抢占重放”。
  - 每次 `sample()` 采出新 token 送入 `self.output.push(...)` 后，若未达到停止条件，直接 `self.tokens.push(token)` 与 `self.positions.push([self.tokens.len() - 1; 3])`。
  - **抢占（`detach_for_preempt`）**：只需清除 `seq`（变为 `None`）、重置 `position = 0` 与 `next_capture_at = None`，保留 `tokens`、`prompt_len`、`sampler`、`output`、`outbox` 及耗时统计，推入 `waiting` 队头。即使同一条请求被连续抢占多次，也不会重复追加任何 token。
  - **重放完成后衔接**：重放期间只跑前向且中间 span `logits = false`，直到最后一跳覆盖到 `tokens.len()` 时 `logits = true`，采样得到下一个全新 token 送入 `output.push`；已发送给客户端的旧 token 绝不重复输出或重复送入 `sampler`。

### 5.2 主循环调度顺序（保证进度、避免活锁）

每个 worker tick 按固定 4 步执行：

1. **回收与背压保活（`reap`）**：
   - 遍历 `waiting`：对普通待入槽请求检查 `cancelled()`；对**被抢占的 `Resumed` 请求**同样执行 `outbox.flush(now)`、取消与超时检查（避免给已断连或卡死超时的客户端白做重算）；同时 `deadline()` 合并计算 `active`、`terminal` 和 `waiting` 中 `Resumed` 请求的最小背压超时。
   - 遍历 `active`：执行 `outbox.flush(now)`，对已完成、已取消或背压超时的槽调用 `retire()` → `model.release(seq)`。
2. **先为已有活跃请求规划本步，必要时 LIFO 抢占（`plan_active`）**：
   - **优先所有非阻塞 Decode 槽位（各 1 行）**：
     - 计算 `needed = model.step_blocks_needed(&decode_spans)`。
     - `while model.kv_free_blocks() < needed`：
       - 按 LIFO 选最晚入槽的活跃请求（优先挑尚在 prefill 阶段的活跃槽；跳过唯一剩余的活跃槽）；
       - 调用 `model.release(victim.seq)` 释放槽位与块引用，将 `victim` 退回 `waiting` 队头，标记 `preempted = true`；
       - **每释放一个 victim 后重新查询 `kv_free_blocks()` 与重算 `needed`**（释放与其他活跃请求共享的页可能不立即释放空块，必须循环至满足条件）。
   - **用剩余 `max_rows` 与剩余块填充已有活跃 Prefill 槽位（支持单步多 prefill 拼批）**：
     - 从 `prefill_cursor` 起轮转遍历所有非阻塞活跃 prefill 槽位：
       - 计算可跑行数 `rows = (tokens.len() - pos).min(remaining_rows).min(caps.max_span_rows)`，若存在 `next_capture_at > pos` 则截短至 `next_capture_at - pos`；
       - 查询此 span 所需新块数 `need`；若超出当前剩余空闲块 `avail_blocks`，则将 `rows` 缩窄到 `avail_blocks` 可容纳的最大整页边界（至少保留 1 行）；
       - 若本步 `plan` 为空（全员都在 prefill）且当前可用块连 1 行都放不下，则同样触发 LIFO 抢占解除死锁；否则加入 `plan` 并扣减 `remaining_rows` 与 `avail_blocks`。
3. **再用剩余槽位与剩余块准入新请求（`admit_new`）**：
   - **仅当本步未发生抢占（`!preempted`）**、存在空闲执行槽、且 `remaining_rows > 0` 时尝试准入 `waiting` 队头（被抢占的 `Resumed` 请求已在队头，优先恢复）：
     - 从等待请求取已准备好的页哈希与输入长度，调用 `preview = model.preview_admit(input)`。每次检查都重查当前可用页及引用数。
     - 从当前空闲块数扣除活跃请求走完已知输入仍需的块，得到本轮准入预算。新请求与恢复请求都以完整已知历史做容量检查，成本为 `preview.required_blocks`。预算足够才调用 `model.admit(input)`，同一轮后续准入预算扣除该完整成本；
     - 准入成功立即扣减 `avail_blocks`（已含被激活的热缓存块与初始私有块），若 `remaining_rows > 0` 顺势将该请求的首段 prefill 纳入本步 `plan`（已预分配首块私有页，故首页内行数为 0 增量块）。
     - vLLM V1 的 `full_sequence_must_fit` 同样先检查当前完整序列能否容纳，再按本步 token 数分配。这里每次准入也考虑本地其他请求尚未执行的 prefill 或重放分块。[vLLM v0.25.1 KVCacheManager](https://github.com/vllm-project/vllm/blob/v0.25.1/vllm/v1/core/kv_cache_manager.py#L376-L410)
4. **执行与更新（`execute`）**：
   - 调用 `model.execute_step(&spans)`：
     - `Ok(out)`：推进各请求 `position`、更新 `next_capture_at`、对返回 logits 的请求采样；
     - `Err(StepError::Reservation(seq, err))`：native 借页或同步失败（已在模型侧逐层回滚），仅 retire 出错序列 `seq`；
     - `Err(StepError::Rejected(err))` / `Err(StepError::Device(err))`：沿用现有错误与 worker poison 语义。

---

## 6. 监控指标（`/health`）更新

涉及文件：[src/engine.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/engine.rs#L286-L320)、[tests/tools/batch_prefix_sse.py](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/tests/tools/batch_prefix_sse.py)。

- `batch` 新增：`preemptions`（抢占总次数）、`recomputed_rows`（因抢占重算的总行数）。
- `batch_prefix` 精简为统一块池视图（删除 `retained_*`、`index_only_pages`、`reserved_active_tokens`、`active_tokens_available`）：
  - `kv_pool_tokens`、`page_size`、`total_blocks`、`free_blocks`、`cached_blocks`（`ref_cnt == 0` 的 `Sealed` 块）、`active_blocks`（`ref_cnt > 0` 的块）、`hits`、`misses`、`blocks_sealed`、`block_evictions`
  - `ssm_pool`（Hybrid 模型输出）：`total_slots`、`cached_slots`、`hits`、`zero_copy_hits`、`copy_hits`、`captures`、`evictions`、`capture_skipped_budget`
- `kv_pools`（每 IOMMU domain）：`iommu_domain_id`、`max_pages`、`allocated_pages`、`free_pages`、`allocated_bytes`、`capacity_bytes`。

---

## 7. 文件改动清单

| 序号 | 文件 | 改动摘要 |
| ---: | --- | --- |
| 1 | [native/rk_npu_matmul/include/rk_npu_attention_f16.h](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/native/rk_npu_matmul/include/rk_npu_attention_f16.h) | 删 `prefix_*` / `set_active` / `host_bytes`，增 `page_seal` / `page_free` / `cache_attach_pages`，精简 `pool_info`。 |
| 2 | [native/rk_npu_matmul/src/rk_npu_attention_f16_internal.h](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/native/rk_npu_matmul/src/rk_npu_attention_f16_internal.h) | 删 `Buffer`/`PagePool`/`Cache` 跨语言引用记账与 `active`，定义 `rk_npu_attention_f16_page`（含全页 `kv_tile/32` 个 stripe）。 |
| 3 | [native/rk_npu_matmul/src/rk_npu_attention_f16_cache.cpp](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/native/rk_npu_matmul/src/rk_npu_attention_f16_cache.cpp) | 删 `PagePool::account` 与 `Cache::set_active`，简化 `release_pages`。 |
| 4 | [native/rk_npu_matmul/src/rk_npu_attention_f16.cpp](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/native/rk_npu_matmul/src/rk_npu_attention_f16.cpp) | 实现 `page_seal` / `page_free` / `cache_attach_pages`，删旧 `prefix_*` / `set_active` / `host_bytes`。 |
| 5 | [src/npu.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/npu.rs) & [src/npu/attention.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/npu/attention.rs) | 删 `reserved_attention` / `reserve_tail` / `AttentionPrefix`；实现 `AttentionPage` 与 `seal_page` / `attach_pages`。 |
| 6 | [src/cli.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/cli.rs) & [src/cli/tune.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/cli/tune.rs) | 收敛 `--kv-pool-tokens`、`--attention-tile`、`--prefix-cache-mib` 默认值与校验，更新 CLI 单元测试。 |
| 7 | [src/model/batch.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/model/batch.rs) + 新增 `src/model/batch/kv_pool.rs` | 删 `BatchKvPoolUsage`、非池化分支与 `retained`；实现 `BlockHash`、`KvBlockManager` 与收口后的 `BatchModel` trait 及共享控制器。 |
| 8 | [src/model/dense.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/model/dense.rs) & [src/model/dense/step.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/model/dense/step.rs) | 接入新版 `BatchModel` 与 `KvBlockManager`，移除重复转发样板。 |
| 9 | [src/layers/gated_delta/state.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/layers/gated_delta/state.rs)、[src/model/qwen35/load.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/model/qwen35/load.rs)、[src/model/qwen35/step.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/model/qwen35/step.rs) + 新增 `src/model/batch/ssm_pool.rs` 与模型状态适配器 | 阶段 1 接入 `KvBlockManager`；阶段 2 为 `LayerState` 增加原位 `swap`/`copy` 检查点方法，落地 `SsmCheckpointPool`（保留执行槽原位 `LayerState`，不动 `forward_spans`）。 |
| 10 | [src/engine/batch/mod.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/engine/batch/mod.rs)、[request.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/engine/batch/request.rs)、[scheduler.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/engine/batch/scheduler.rs) | 删除 [src/engine/batch/prefix.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/engine/batch/prefix.rs)；改为单份 `tokens` 历史、先活跃后准入、LIFO 抢占重算、多 prefill 拼批与 `waiting` 中 `outbox` 保活。 |
| 11 | [src/engine/batch/tests.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/engine/batch/tests.rs)、[src/model/batch/tests.rs](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/src/model/batch/tests.rs)、[tests/tools/batch_prefix_sse.py](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/tests/tools/batch_prefix_sse.py)、[README.md](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/README.md)、[README_zh.md](file:///home/zt/rk3588-nn/expr/open_rknpu2_lm_infer/README_zh.md) | 更新单元测试、板端 SSE 回归脚本与用户文档。 |

---

## 8. 验收标准与测试清单

所有编译与运行测试直接通过 `remoterun` 在 RK3588 板端执行。

### 8.1 单元测试

1. **Native C++ 单页测试**：
   - 跨多页（128 / 256 / 512）`page_seal` + `cache_attach_pages` 后，分别在 LUT 开启与关闭模式下，与冷跑连续执行结果逐位一致。
   - 挂接多页后测试：① 查询第 1 页内部历史位置；② 释放外部 `rk_npu_attention_f16_page` 句柄后（`use_count == 1`）做页内 `truncate()`；③ 共享页内部 `truncate()`（`use_count > 1`）返回 `RK_NPU_ERR_PARAM`。
   - 池容量极限下，drop 最后一个 `rk_npu_attention_f16_page` 句柄后立即可借出新页，无泄漏。
2. **`KvBlockManager` 测试**：
   - 链式哈希连续命中、中途分叉截断、并发重复封页时的物理页守恒。
   - `preview_admit` 精确区分 `ref_cnt == 0` 热缓存块（计入净消耗）与 `ref_cnt > 0` 活跃共享块（0 增量成本），验证连准入多个请求时绝不超卖。
   - LRU 淘汰顺序：优先 `Free` → 再按 LRU 淘汰 `ref_cnt == 0` 的 `Sealed` 块，绝不淘汰 `ref_cnt > 0` 的活跃块。
   - 模拟单层 `reserve` 失败，验证已 `reserve` 层 `trim_reservation()` + 本步新增逻辑 `Private` 块完整回滚且不影响同批其余序列。
3. **`Scheduler` 抢占重算与边界测试**：
   - 紧池场景（如 4 块跑 2 条请求）触发 LIFO 抢占（含连续两次抢占同一请求、以及释放共享页零收益时继续抢占下一个 victim）：验证无活锁、无重复发射 token、采样连贯且 `usage.prompt_tokens` 仍等于原始 prompt 长度。
   - `kv_pool_tokens < context` 时，单请求生成长度被封顶至 `kv_pool_tokens - prompt_len` 并以 `finish_reason = "length"` 正常结束。
   - 被抢占退回 `waiting` 的请求在客户端断连或背压超时时被及时回收，不白做重算。
   - 单步可同时拼入多个短 prefill 槽位。
4. **`SsmCheckpointPool` 测试（阶段 2）**：
   - 独占恢复走 `std::mem::swap` 零拷贝路径（`zero_copy_hits` 递增）；共享分支走 `clone_from` 且源条目保留。
   - prompt 恰好结束在满页边界时，本轮命中上限为上一满页，但算完后可发布末满页供后续更长续聊命中。
   - `shared == true` 祖先条目在 LRU 淘汰中优先于 `shared == false` 条目受到保护；`--prefix-cache-mib 0` 时池为空、跳过抓拍且推理正常。

### 8.2 板端端到端验收（Qwen3-4B Dense 与 Qwen3.5-4B）

1. **数值一致性**：从缓存满页恢复后接续两个不同后缀，与相同分块冷路径对比全词表 logits 逐位一致（Dense 与 Qwen3.5 CPU GDN 路径；Qwen3.5 TF32 路径按同分块校验）。
2. **并发共享与多轮续聊**：
   - 请求 A 建缓存并完成后，B、C 并发从共享前缀启动并各自生成不同后缀，验证 `cached_tokens`、`blocks_sealed`、`hits` 与文本归属正确。
   - Qwen3.5 连续多轮对话（跨 128-token 页边界生成后发下一轮），验证通过 decode 跨页边界检查点自动命中，TTFT 显著下降。
3. **高压抢占稳定性**：小容量 `--kv-pool-tokens`（如 1024）配合 `--parallel 4` 并发 4 条长输出请求，确认触发 `preemptions > 0`、无 OOM/IOVA 报错、全部请求返回完整流式 SSE，结束后 `active_blocks == 0`、`free_blocks == total_blocks`、各 IOMMU domain 池无页泄漏。
4. **IOVA 与内存回归**：确认启动日志各 IOMMU domain 的 `iova_headroom_estimate_bytes > 0`，Qwen3.5 在默认 `--prefix-cache-mib 256` 下压测全程 RSS 稳定无泄漏。
