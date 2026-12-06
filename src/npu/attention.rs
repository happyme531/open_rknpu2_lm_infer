//! Native FP16 Attention cache, staging and execution.
use super::*;

pub struct Attention {
    pub(super) cache: Mutex<Option<Handle<rk_npu_attention_f16_cache>>>,
    pub(super) rk3562_cache: Option<Mutex<Handle<rk_npu_rk3562_kv_cache>>>,
    pub(super) cpu_cache: Option<Mutex<CpuKvCache>>,
    pub(super) query_heads: usize,
    pub(super) kv_heads: usize,
    pub(super) dimension: usize,
    pub(super) tile: usize,
    pub(super) lut_exp: bool,
    pub(super) softmax_scale: f32,
    pub(super) owner: Backend,
}

#[derive(Default)]
pub(super) struct CpuKvCache {
    // One contiguous token-major vector per KV head. CPU attention walks a
    // single head across the context; keeping heads separate avoids stepping
    // over other heads' cache lines for every token.
    key: Vec<Vec<f32>>,
    value: Vec<Vec<f32>>,
    length: usize,
    /// Rows of K/V the native RK3562 cache holds.  It lags behind while the
    /// short-context steps run on the CPU, and is topped up from this copy
    /// before a step goes back to the NPU.
    native_len: usize,
}

impl CpuKvCache {
    fn ensure_heads(&mut self, heads: usize) {
        self.key.resize_with(heads, Vec::new);
        self.value.resize_with(heads, Vec::new);
    }

    fn reserve(&mut self, heads: usize, dimension: usize, rows: usize) {
        self.ensure_heads(heads);
        let elements = rows * dimension;
        for cache in self.key.iter_mut().chain(&mut self.value) {
            cache.reserve(elements.saturating_sub(cache.len()));
        }
    }

    fn append(
        &mut self,
        key: &[f32],
        value: &[f32],
        rows: usize,
        position: usize,
        heads: usize,
        dimension: usize,
    ) -> Result<()> {
        ensure!(self.length == position, "CPU KV cache position mismatch");
        ensure!(
            key.len() == rows * heads * dimension && value.len() == key.len(),
            "CPU KV append shape mismatch"
        );
        self.ensure_heads(heads);
        for head in 0..heads {
            ensure!(
                self.key[head].len() == position * dimension
                    && self.value[head].len() == position * dimension,
                "CPU per-head KV cache position mismatch"
            );
            for row in 0..rows {
                let source = (row * heads + head) * dimension;
                self.key[head].extend_from_slice(&key[source..source + dimension]);
                self.value[head].extend_from_slice(&value[source..source + dimension]);
            }
        }
        self.length += rows;
        Ok(())
    }

    fn truncate(&mut self, rows: usize, dimension: usize) {
        for cache in self.key.iter_mut().chain(&mut self.value) {
            cache.truncate(rows * dimension);
        }
        self.length = rows;
    }

    fn clear(&mut self) {
        for cache in self.key.iter_mut().chain(&mut self.value) {
            cache.clear();
        }
        self.length = 0;
        self.native_len = 0;
    }

    fn allocated_bytes(&self) -> u64 {
        self.key
            .iter()
            .chain(&self.value)
            .map(|cache| cache.capacity() as u64 * 4)
            .sum()
    }
}

/// Whether a step of `rows` rows at `position` runs on the CPU.  The native
/// RK3562 attention spends two blocking submits per query head and tile on
/// a step, about a microsecond per query row and key row per layer; the CPU
/// tiles take the same rows in a fraction of that at every step measured
/// on the board, so every step runs on the CPU.
pub(super) fn cpu_attention(rows: usize, position: usize) -> bool {
    let _ = (rows, position);
    true
}

/// Rows of one piece of a CPU attention step.  The softmax state of the
/// piece stays in the L1 cache while it walks the keys.
const ROW_BLOCK: usize = 8;
/// Keys at least in one key range of a CPU attention step.
const RANGE_KEYS: usize = 64;
/// Maximum of a softmax state that has seen no key.  It is finite, so a lane
/// of a tile without a key in its piece rescales by zero instead of by a
/// difference of two infinities.
const EMPTY_MAX: f32 = -1.0e30;

/// One piece of a CPU attention step: the rows of one block over one range
/// of the keys of one KV head, as unnormalised softmax state.  Every lane
/// of a tile, one row and query head of the KV head, holds one state.
struct Piece {
    max: Vec<f32>,
    sum: Vec<f32>,
    acc: Vec<f32>,
}

/// Requests a cache line for a load without waiting for it.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn prefetch(address: *const f32) {
    // SAFETY: a prefetch of a readable address changes no register and no
    // memory.
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{address}]",
            address = in(reg) address,
            options(nostack, preserves_flags)
        );
    }
}

/// Sealing could not allocate host metadata; the live cache is still usable.
#[derive(Debug)]
pub(crate) struct PageSealNoMemory;

impl std::fmt::Display for PageSealNoMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("insufficient memory to seal KV page")
    }
}

impl std::error::Error for PageSealNoMemory {}

pub(crate) struct AttentionPage {
    pub(crate) metadata_bytes: u64,
    handle: Handle<rk_npu_attention_f16_page>,
    _owner: Backend,
}

/// Noncausal Attention with sequence-local scratch, freed on drop.
pub struct FullAttention {
    pub(super) logical_dim: usize,
    pub(super) kv: Handle<rk_npu_attention_f16_cache>,
    pub(super) work: AttentionWork,
    pub(super) owner: Backend,
}

pub(super) fn pack_half(input: &[f32], output: &mut [u16]) {
    let mut first = 0;
    #[cfg(target_arch = "aarch64")]
    while first + 8 <= input.len() {
        unsafe {
            core::arch::asm!(
                "ld1 {{v0.4s, v1.4s}}, [{source}]",
                "fcvtn v2.4h, v0.4s",
                "fcvtn2 v2.8h, v1.4s",
                "st1 {{v2.8h}}, [{target}]",
                source = in(reg) input.as_ptr().add(first),
                target = in(reg) output.as_mut_ptr().add(first),
                out("v0") _, out("v1") _, out("v2") _,
                options(nostack),
            );
        }
        first += 8;
    }
    for (&value, encoded) in input[first..].iter().zip(output[first..].iter_mut()) {
        *encoded = f16::from_f32(value).to_bits();
    }
    debug_assert!(
        output[..input.len()]
            .iter()
            .all(|&value| value & 0x7c00 != 0x7c00),
        "nonfinite/overflowed FP16 attention input"
    );
}
impl FullAttention {
    /// Stateless image attention with FP16 storage at both boundaries.
    pub fn run_full_half(
        &mut self,
        q: &[u16],
        k: &[u16],
        v: &[u16],
        output: &mut [u16],
        rows: usize,
    ) -> Result<()> {
        let b = self.owner.0.lock().unwrap();
        let w = &mut self.work;
        let logical = self.logical_dim;
        let (heads, d) = (w.config.query_heads as usize, w.config.head_dim as usize);
        ensure!(
            rows > 0 && rows <= w.config.max_capacity as usize,
            "image FP16 Attention rows={rows} exceed prepared buffer capacity={}",
            w.config.max_capacity
        );
        ensure!(
            [q.len(), k.len(), v.len(), output.len()]
                .iter()
                .all(|n| *n == rows * heads * logical),
            "full FP16 attention tensor shape mismatch"
        );
        let context = b.context.raw;
        // Staging buffers are zero-initialized. Every head uses a fixed padded
        // stride, so its tail stays zero across tiles and subsequent crops.
        w.k.resize(rows * heads * d, 0);
        w.v.resize(rows * heads * d, 0);
        for h in 0..heads {
            for r in 0..rows {
                let s = (r * heads + h) * logical;
                let t = (h * rows + r) * d;
                w.k[t..t + logical].copy_from_slice(&k[s..s + logical]);
                w.v[t..t + logical].copy_from_slice(&v[s..s + logical]);
            }
        }
        check(
            unsafe {
                rk_npu_attention_f16_cache_load(
                    context,
                    self.kv.raw,
                    w.k.as_ptr(),
                    w.v.as_ptr(),
                    rows as i32,
                )
            },
            "load full FP16 image KV",
        )?;
        let step = w.config.max_query_rows as usize;
        w.output_half.resize(step * heads * d, 0);
        for offset in (0..rows).step_by(step) {
            let m = step.min(rows - offset);
            for h in 0..heads {
                for r in 0..m {
                    let s = ((offset + r) * heads + h) * logical;
                    let t = (h * m + r) * d;
                    w.q[t..t + logical].copy_from_slice(&q[s..s + logical]);
                }
            }
            check(
                unsafe {
                    rk_npu_attention_f16_run_half(
                        context,
                        w.workspace.raw,
                        self.kv.raw,
                        w.q.as_ptr(),
                        m as i32,
                        offset as i32,
                        w.output_half.as_mut_ptr(),
                        ptr::null_mut(),
                        ptr::null(),
                    )
                },
                "noncausal FP16 image attention",
            )?;
            for h in 0..heads {
                for r in 0..m {
                    let t = ((offset + r) * heads + h) * logical;
                    let s = (h * m + r) * d;
                    output[t..t + logical].copy_from_slice(&w.output_half[s..s + logical]);
                }
            }
        }
        Ok(())
    }
    /// Stateless noncausal attention over one complete image. All K/V rows are
    /// loaded before tiled queries; no padding rows enter the cache.
    pub fn run_full(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        rows: usize,
    ) -> Result<()> {
        let b = self.owner.0.lock().unwrap();
        let w = &mut self.work;
        let logical = self.logical_dim;
        let (heads, d) = (w.config.query_heads as usize, w.config.head_dim as usize);
        ensure!(
            rows > 0 && rows <= w.config.max_capacity as usize,
            "image Attention rows={rows} exceed prepared buffer capacity={}",
            w.config.max_capacity
        );
        ensure!(
            [q.len(), k.len(), v.len(), output.len()]
                .iter()
                .all(|n| *n == rows * heads * logical),
            "full attention tensor shape mismatch"
        );
        let context = b.context.raw;
        w.k.resize(rows * heads * d, 0);
        w.v.resize(rows * heads * d, 0);
        for h in 0..heads {
            for r in 0..rows {
                let s = (r * heads + h) * logical;
                let t = (h * rows + r) * d;
                pack_half(&k[s..s + logical], &mut w.k[t..t + logical]);
                pack_half(&v[s..s + logical], &mut w.v[t..t + logical]);
            }
        }
        check(
            unsafe {
                rk_npu_attention_f16_cache_load(
                    context,
                    self.kv.raw,
                    w.k.as_ptr(),
                    w.v.as_ptr(),
                    rows as i32,
                )
            },
            "load full image KV",
        )?;
        let step = w.config.max_query_rows as usize;
        for offset in (0..rows).step_by(step) {
            let m = step.min(rows - offset);
            for h in 0..heads {
                for r in 0..m {
                    let s = ((offset + r) * heads + h) * logical;
                    let t = (h * m + r) * d;
                    pack_half(&q[s..s + logical], &mut w.q[t..t + logical]);
                }
            }
            check(
                unsafe {
                    rk_npu_attention_f16_run(
                        context,
                        w.workspace.raw,
                        self.kv.raw,
                        w.q.as_ptr(),
                        m as i32,
                        offset as i32,
                        w.output.as_mut_ptr(),
                        ptr::null_mut(),
                        ptr::null(),
                    )
                },
                "noncausal image attention",
            )?;
            for h in 0..heads {
                for r in 0..m {
                    let t = ((offset + r) * heads + h) * logical;
                    let s = (h * m + r) * d;
                    output[t..t + logical].copy_from_slice(&w.output[s..s + logical]);
                }
            }
        }
        Ok(())
    }
}
/// Kernels of the CPU attention over the host KV cache.  A step is computed
/// in tiles of four queries by four keys: four heads of one row read the
/// same four key rows, so every load feeds several FMAs on a core whose
/// loads cost more than its FMAs.
///
/// The accumulations are `vfmaq_*`.  `vmlaq_*` is a multiply followed by a
/// separate add, two vector slots where this core has one per cycle.
#[cfg(target_arch = "aarch64")]
mod decode_neon {
    use core::arch::aarch64::*;

    /// `exp(x)` for `x` in [-80, 0]: range reduction by ln2 and a degree-7
    /// Taylor polynomial, the same as the library's RK3562 softmax, with a
    /// relative error below 1e-6 on that range.
    #[target_feature(enable = "neon")]
    #[inline]
    fn exp4(x: float32x4_t) -> float32x4_t {
        let x = vmaxq_f32(x, vdupq_n_f32(-80.0));
        let fx = vaddq_f32(vmulq_n_f32(x, std::f32::consts::LOG2_E), vdupq_n_f32(0.5));
        let mut ni = vcvtq_s32_f32(fx);
        let mut nf = vcvtq_f32_s32(ni);
        nf = vsubq_f32(
            nf,
            vbslq_f32(vcltq_f32(fx, nf), vdupq_n_f32(1.0), vdupq_n_f32(0.0)),
        );
        ni = vcvtq_s32_f32(nf);
        // ln2 split into a part nf multiplies exactly and the rest.
        let mut r = vsubq_f32(x, vmulq_n_f32(nf, 0.693_145_75));
        r = vsubq_f32(r, vmulq_n_f32(nf, 1.428_606_8e-6));
        let mut p = vdupq_n_f32(1.0 / 5040.0);
        p = vaddq_f32(vdupq_n_f32(1.0 / 720.0), vmulq_f32(r, p));
        p = vaddq_f32(vdupq_n_f32(1.0 / 120.0), vmulq_f32(r, p));
        p = vaddq_f32(vdupq_n_f32(1.0 / 24.0), vmulq_f32(r, p));
        p = vaddq_f32(vdupq_n_f32(1.0 / 6.0), vmulq_f32(r, p));
        p = vaddq_f32(vdupq_n_f32(0.5), vmulq_f32(r, p));
        p = vaddq_f32(vdupq_n_f32(1.0), vmulq_f32(r, p));
        p = vaddq_f32(vdupq_n_f32(1.0), vmulq_f32(r, p));
        let bits = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
        vmulq_f32(p, vreinterpretq_f32_s32(bits))
    }

    /// Writes `out[a][b] = scale * dot(q[a], k[b])` over `d` floats.
    ///
    /// # Safety
    /// Every query and key pointer must cover `d` floats, `d` a multiple
    /// of four.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn tile_scores(
        q: [*const f32; 4],
        k: [*const f32; 4],
        d: usize,
        scale: f32,
        out: &mut [[f32; 4]; 4],
    ) {
        unsafe {
            // The sixteen accumulators are spelled out so that they stay in
            // registers; a core spends more time on a load than on an FMA.
            let zero = vdupq_n_f32(0.0);
            let (mut a0, mut b0, mut c0, mut e0) = (zero, zero, zero, zero);
            let (mut a1, mut b1, mut c1, mut e1) = (zero, zero, zero, zero);
            let (mut a2, mut b2, mut c2, mut e2) = (zero, zero, zero, zero);
            let (mut a3, mut b3, mut c3, mut e3) = (zero, zero, zero, zero);
            let mut i = 0;
            while i < d {
                let k0 = vld1q_f32(k[0].add(i));
                let k1 = vld1q_f32(k[1].add(i));
                let k2 = vld1q_f32(k[2].add(i));
                let k3 = vld1q_f32(k[3].add(i));
                let x = vld1q_f32(q[0].add(i));
                a0 = vfmaq_f32(a0, x, k0);
                b0 = vfmaq_f32(b0, x, k1);
                c0 = vfmaq_f32(c0, x, k2);
                e0 = vfmaq_f32(e0, x, k3);
                let x = vld1q_f32(q[1].add(i));
                a1 = vfmaq_f32(a1, x, k0);
                b1 = vfmaq_f32(b1, x, k1);
                c1 = vfmaq_f32(c1, x, k2);
                e1 = vfmaq_f32(e1, x, k3);
                let x = vld1q_f32(q[2].add(i));
                a2 = vfmaq_f32(a2, x, k0);
                b2 = vfmaq_f32(b2, x, k1);
                c2 = vfmaq_f32(c2, x, k2);
                e2 = vfmaq_f32(e2, x, k3);
                let x = vld1q_f32(q[3].add(i));
                a3 = vfmaq_f32(a3, x, k0);
                b3 = vfmaq_f32(b3, x, k1);
                c3 = vfmaq_f32(c3, x, k2);
                e3 = vfmaq_f32(e3, x, k3);
                i += 4;
            }
            out[0] = [
                vaddvq_f32(a0),
                vaddvq_f32(b0),
                vaddvq_f32(c0),
                vaddvq_f32(e0),
            ];
            out[1] = [
                vaddvq_f32(a1),
                vaddvq_f32(b1),
                vaddvq_f32(c1),
                vaddvq_f32(e1),
            ];
            out[2] = [
                vaddvq_f32(a2),
                vaddvq_f32(b2),
                vaddvq_f32(c2),
                vaddvq_f32(e2),
            ];
            out[3] = [
                vaddvq_f32(a3),
                vaddvq_f32(b3),
                vaddvq_f32(c3),
                vaddvq_f32(e3),
            ];
            for row in out {
                for score in row {
                    *score *= scale;
                }
            }
        }
    }

    /// The softmax step of four tiles, sixteen keys, and their share of the
    /// weighted V sum.  `scores[t][a][b]` is the scaled score of query `a`
    /// against key `b` of tile `t`, and negative infinity for a key the row
    /// does not see.  `max[a]`, `sum[a]` and the `d` floats at `acc[a * d..]`
    /// are the softmax state of query `a`.  A query that sees none of the
    /// sixteen keys keeps its state.
    ///
    /// # Safety
    /// `acc` covers `4 * d` floats and every value pointer `d`.
    #[target_feature(enable = "neon")]
    #[allow(
        clippy::needless_range_loop,
        reason = "The index picks the lane of several vectors at once."
    )]
    pub(super) unsafe fn block_step(
        scores: &[[[f32; 4]; 4]; 4],
        max: &mut [f32; 4],
        sum: &mut [f32; 4],
        d: usize,
        v: &[[*const f32; 4]; 4],
        acc: *mut f32,
    ) {
        unsafe {
            let seen = vdupq_n_f32(-1.0e30);
            let zero = vdupq_n_f32(0.0);
            let mut next = [0f32; 4];
            for a in 0..4 {
                let mut top = vmaxq_f32(
                    vld1q_f32(scores[0][a].as_ptr()),
                    vld1q_f32(scores[1][a].as_ptr()),
                );
                top = vmaxq_f32(top, vld1q_f32(scores[2][a].as_ptr()));
                top = vmaxq_f32(top, vld1q_f32(scores[3][a].as_ptr()));
                // A lane that has seen no key keeps a finite maximum: the
                // rescaling factor of a lane at -inf would be inf - inf.
                next[a] = vmaxvq_f32(top).max(max[a]).max(super::EMPTY_MAX);
            }
            // The four rescaling factors of one vector exponential.
            let factor: [f32; 4] = core::mem::transmute(exp4(vsubq_f32(
                vld1q_f32(max.as_ptr()),
                vld1q_f32(next.as_ptr()),
            )));
            // weights[query][tile]
            let mut weights = [[zero; 4]; 4];
            for a in 0..4 {
                let mut total = zero;
                for (t, weights) in weights[a].iter_mut().enumerate() {
                    let score = vld1q_f32(scores[t][a].as_ptr());
                    // A masked score is -inf, whose exponential underflows
                    // rather than vanishing: drop it.
                    *weights = vbslq_f32(
                        vcgtq_f32(score, seen),
                        exp4(vsubq_f32(score, vdupq_n_f32(next[a]))),
                        zero,
                    );
                    total = vaddq_f32(total, *weights);
                }
                sum[a] = sum[a] * factor[a] + vaddvq_f32(total);
                max[a] = next[a];
            }
            // The four accumulator lines of a dimension vector stay in
            // registers over all sixteen keys: a step of this core costs
            // its memory operations rather than its FMAs.
            let [
                [w00, w01, w02, w03],
                [w10, w11, w12, w13],
                [w20, w21, w22, w23],
                [w30, w31, w32, w33],
            ] = weights;
            let (f0, f1, f2, f3) = (
                vdupq_n_f32(factor[0]),
                vdupq_n_f32(factor[1]),
                vdupq_n_f32(factor[2]),
                vdupq_n_f32(factor[3]),
            );
            let (r1, r2, r3) = (acc.add(d), acc.add(2 * d), acc.add(3 * d));
            for i in (0..d).step_by(4) {
                // A line is rescaled as it is read in.
                let o0 = vmulq_f32(vld1q_f32(acc.add(i)), f0);
                let o1 = vmulq_f32(vld1q_f32(r1.add(i)), f1);
                let o2 = vmulq_f32(vld1q_f32(r2.add(i)), f2);
                let o3 = vmulq_f32(vld1q_f32(r3.add(i)), f3);
                let v0 = vld1q_f32(v[0][0].add(i));
                let v1 = vld1q_f32(v[0][1].add(i));
                let v2 = vld1q_f32(v[0][2].add(i));
                let v3 = vld1q_f32(v[0][3].add(i));
                let o0 = vfmaq_laneq_f32(o0, v0, w00, 0);
                let o0 = vfmaq_laneq_f32(o0, v1, w00, 1);
                let o0 = vfmaq_laneq_f32(o0, v2, w00, 2);
                let o0 = vfmaq_laneq_f32(o0, v3, w00, 3);
                let o1 = vfmaq_laneq_f32(o1, v0, w10, 0);
                let o1 = vfmaq_laneq_f32(o1, v1, w10, 1);
                let o1 = vfmaq_laneq_f32(o1, v2, w10, 2);
                let o1 = vfmaq_laneq_f32(o1, v3, w10, 3);
                let o2 = vfmaq_laneq_f32(o2, v0, w20, 0);
                let o2 = vfmaq_laneq_f32(o2, v1, w20, 1);
                let o2 = vfmaq_laneq_f32(o2, v2, w20, 2);
                let o2 = vfmaq_laneq_f32(o2, v3, w20, 3);
                let o3 = vfmaq_laneq_f32(o3, v0, w30, 0);
                let o3 = vfmaq_laneq_f32(o3, v1, w30, 1);
                let o3 = vfmaq_laneq_f32(o3, v2, w30, 2);
                let o3 = vfmaq_laneq_f32(o3, v3, w30, 3);
                let v0 = vld1q_f32(v[1][0].add(i));
                let v1 = vld1q_f32(v[1][1].add(i));
                let v2 = vld1q_f32(v[1][2].add(i));
                let v3 = vld1q_f32(v[1][3].add(i));
                let o0 = vfmaq_laneq_f32(o0, v0, w01, 0);
                let o0 = vfmaq_laneq_f32(o0, v1, w01, 1);
                let o0 = vfmaq_laneq_f32(o0, v2, w01, 2);
                let o0 = vfmaq_laneq_f32(o0, v3, w01, 3);
                let o1 = vfmaq_laneq_f32(o1, v0, w11, 0);
                let o1 = vfmaq_laneq_f32(o1, v1, w11, 1);
                let o1 = vfmaq_laneq_f32(o1, v2, w11, 2);
                let o1 = vfmaq_laneq_f32(o1, v3, w11, 3);
                let o2 = vfmaq_laneq_f32(o2, v0, w21, 0);
                let o2 = vfmaq_laneq_f32(o2, v1, w21, 1);
                let o2 = vfmaq_laneq_f32(o2, v2, w21, 2);
                let o2 = vfmaq_laneq_f32(o2, v3, w21, 3);
                let o3 = vfmaq_laneq_f32(o3, v0, w31, 0);
                let o3 = vfmaq_laneq_f32(o3, v1, w31, 1);
                let o3 = vfmaq_laneq_f32(o3, v2, w31, 2);
                let o3 = vfmaq_laneq_f32(o3, v3, w31, 3);
                let v0 = vld1q_f32(v[2][0].add(i));
                let v1 = vld1q_f32(v[2][1].add(i));
                let v2 = vld1q_f32(v[2][2].add(i));
                let v3 = vld1q_f32(v[2][3].add(i));
                let o0 = vfmaq_laneq_f32(o0, v0, w02, 0);
                let o0 = vfmaq_laneq_f32(o0, v1, w02, 1);
                let o0 = vfmaq_laneq_f32(o0, v2, w02, 2);
                let o0 = vfmaq_laneq_f32(o0, v3, w02, 3);
                let o1 = vfmaq_laneq_f32(o1, v0, w12, 0);
                let o1 = vfmaq_laneq_f32(o1, v1, w12, 1);
                let o1 = vfmaq_laneq_f32(o1, v2, w12, 2);
                let o1 = vfmaq_laneq_f32(o1, v3, w12, 3);
                let o2 = vfmaq_laneq_f32(o2, v0, w22, 0);
                let o2 = vfmaq_laneq_f32(o2, v1, w22, 1);
                let o2 = vfmaq_laneq_f32(o2, v2, w22, 2);
                let o2 = vfmaq_laneq_f32(o2, v3, w22, 3);
                let o3 = vfmaq_laneq_f32(o3, v0, w32, 0);
                let o3 = vfmaq_laneq_f32(o3, v1, w32, 1);
                let o3 = vfmaq_laneq_f32(o3, v2, w32, 2);
                let o3 = vfmaq_laneq_f32(o3, v3, w32, 3);
                let v0 = vld1q_f32(v[3][0].add(i));
                let v1 = vld1q_f32(v[3][1].add(i));
                let v2 = vld1q_f32(v[3][2].add(i));
                let v3 = vld1q_f32(v[3][3].add(i));
                let o0 = vfmaq_laneq_f32(o0, v0, w03, 0);
                let o0 = vfmaq_laneq_f32(o0, v1, w03, 1);
                let o0 = vfmaq_laneq_f32(o0, v2, w03, 2);
                let o0 = vfmaq_laneq_f32(o0, v3, w03, 3);
                let o1 = vfmaq_laneq_f32(o1, v0, w13, 0);
                let o1 = vfmaq_laneq_f32(o1, v1, w13, 1);
                let o1 = vfmaq_laneq_f32(o1, v2, w13, 2);
                let o1 = vfmaq_laneq_f32(o1, v3, w13, 3);
                let o2 = vfmaq_laneq_f32(o2, v0, w23, 0);
                let o2 = vfmaq_laneq_f32(o2, v1, w23, 1);
                let o2 = vfmaq_laneq_f32(o2, v2, w23, 2);
                let o2 = vfmaq_laneq_f32(o2, v3, w23, 3);
                let o3 = vfmaq_laneq_f32(o3, v0, w33, 0);
                let o3 = vfmaq_laneq_f32(o3, v1, w33, 1);
                let o3 = vfmaq_laneq_f32(o3, v2, w33, 2);
                let o3 = vfmaq_laneq_f32(o3, v3, w33, 3);
                vst1q_f32(acc.add(i), o0);
                vst1q_f32(r1.add(i), o1);
                vst1q_f32(r2.add(i), o2);
                vst1q_f32(r3.add(i), o3);
            }
        }
    }
}

/// The same two kernels without vectors.
#[cfg(not(target_arch = "aarch64"))]
mod decode_neon {
    pub(super) unsafe fn tile_scores(
        q: [*const f32; 4],
        k: [*const f32; 4],
        d: usize,
        scale: f32,
        out: &mut [[f32; 4]; 4],
    ) {
        unsafe {
            for a in 0..4 {
                for b in 0..4 {
                    let mut dot = 0f32;
                    for i in 0..d {
                        dot += *q[a].add(i) * *k[b].add(i);
                    }
                    out[a][b] = dot * scale;
                }
            }
        }
    }

    pub(super) unsafe fn block_step(
        scores: &[[[f32; 4]; 4]; 4],
        max: &mut [f32; 4],
        sum: &mut [f32; 4],
        d: usize,
        v: &[[*const f32; 4]; 4],
        acc: *mut f32,
    ) {
        unsafe {
            for a in 0..4 {
                let next = scores
                    .iter()
                    .map(|tile| tile[a].iter().copied().fold(f32::NEG_INFINITY, f32::max))
                    .fold(f32::NEG_INFINITY, f32::max)
                    .max(max[a])
                    .max(super::EMPTY_MAX);
                let factor = (max[a] - next).exp();
                let weights = scores.map(|tile| {
                    tile[a].map(|score| {
                        if score.is_finite() {
                            (score - next).exp()
                        } else {
                            0.0
                        }
                    })
                });
                sum[a] = sum[a] * factor + weights.iter().flatten().sum::<f32>();
                max[a] = next;
                let row = acc.add(a * d);
                for i in 0..d {
                    *row.add(i) *= factor;
                    for (tile, weights) in weights.iter().enumerate() {
                        for b in 0..4 {
                            *row.add(i) += weights[b] * *v[tile][b].add(i);
                        }
                    }
                }
            }
        }
    }
}

impl Attention {
    /// Rows of one step over the host copy of the KV cache, each row
    /// attending to the keys up to itself.  The step is cut into pieces per
    /// KV head, block of rows and key range, spread over the CPU threads;
    /// the softmax state of the pieces of one row is merged at the end.
    fn cpu_causal(
        &self,
        cache: &CpuKvCache,
        q: &[f32],
        output: &mut [f32],
        rows: usize,
        position: usize,
    ) {
        use rayon::prelude::*;
        let (qh, kh, d) = (self.query_heads, self.kv_heads, self.dimension);
        let group = qh / kh;
        let row = qh * d;
        let blocks = rows.div_ceil(ROW_BLOCK);
        let length = position + rows;
        // One piece per thread where the rows allow it, and never less than
        // RANGE_KEYS keys in a piece.
        let ranges = rayon::current_num_threads()
            .div_ceil(kh * blocks)
            .clamp(1, (length / RANGE_KEYS).max(1));
        let pieces: Vec<Piece> = (0..kh * blocks * ranges)
            .into_par_iter()
            .map(|index| {
                let (chunk, rest) = (index % ranges, index / ranges);
                let (block, head) = (rest % blocks, rest / blocks);
                let first = block * ROW_BLOCK;
                let count = ROW_BLOCK.min(rows - first);
                self.cpu_piece(
                    cache,
                    &q[first * row..],
                    head,
                    count,
                    position + first,
                    chunk * length / ranges..((chunk + 1) * length / ranges).min(length),
                )
            })
            .collect();
        let mut out = vec![0f32; d];
        for block in 0..blocks {
            let first = block * ROW_BLOCK;
            let count = ROW_BLOCK.min(rows - first);
            for r in 0..count {
                for head in 0..kh {
                    let parts = &pieces[(head * blocks + block) * ranges..][..ranges];
                    for h in 0..group {
                        // Row `r` and query head `h` of the KV head are lane
                        // `r * group + h` of the piece.
                        let state = r * group + h;
                        let top = parts
                            .iter()
                            .map(|part| part.max[state])
                            .fold(f32::NEG_INFINITY, f32::max);
                        out[..d].fill(0.0);
                        let mut total = 0f32;
                        for part in parts {
                            let gain = (part.max[state] - top).exp();
                            total += part.sum[state] * gain;
                            for (value, added) in
                                out[..d].iter_mut().zip(&part.acc[state * d..state * d + d])
                            {
                                *value += gain * added;
                            }
                        }
                        let target = &mut output[(first + r) * row + (head * group + h) * d..][..d];
                        if total > 0.0 {
                            target.copy_from_slice(&out[..d]);
                            for value in target {
                                *value /= total;
                            }
                        } else {
                            target.fill(0.0);
                        }
                    }
                }
            }
        }
    }

    /// The rows `0..count` of one block, starting at `position`, over a
    /// range of the keys of KV head `head`.
    fn cpu_piece(
        &self,
        cache: &CpuKvCache,
        q: &[f32],
        head: usize,
        count: usize,
        position: usize,
        range: std::ops::Range<usize>,
    ) -> Piece {
        let std::ops::Range {
            start: from,
            end: to,
        } = range;
        let (qh, kh, d) = (self.query_heads, self.kv_heads, self.dimension);
        let group = qh / kh;
        let row = qh * d;
        // The kernels read the dimension four floats at a time.
        debug_assert!(d.is_multiple_of(4));
        // A lane of a tile is one row and query head of this KV head, numbered
        // row by row, so a KV head whose query heads are not a multiple of four
        // has no lane that repeats a head.
        let pairs = count * group;
        let tiles = pairs.div_ceil(4);
        let mut piece = Piece {
            max: vec![f32::NEG_INFINITY; tiles * 4],
            sum: vec![0f32; tiles * 4],
            acc: vec![0f32; tiles * 4 * d],
        };
        // SAFETY: every tile below stays inside `q` and the cache: the rows
        // and heads of a piece are real, and a key past the end of the range
        // repeats its last row, which the lane then does not see.
        unsafe {
            let (key, value) = (cache.key[head].as_ptr(), cache.value[head].as_ptr());
            let Piece { max, sum, acc } = &mut piece;
            let mut limits: Vec<[usize; 4]> = Vec::with_capacity(tiles);
            let mut queries: Vec<[*const f32; 4]> = Vec::with_capacity(tiles);
            let (mut r, mut h) = (0usize, 0usize);
            for tile in 0..tiles {
                let mut limit = [0usize; 4];
                let mut query = [std::ptr::null(); 4];
                for a in 0..4 {
                    // The lanes of the last tile repeat its last real pair.
                    if tile * 4 + a >= pairs {
                        limit[a] = limit[a - 1];
                        query[a] = query[a - 1];
                        continue;
                    }
                    limit[a] = (position + r + 1).min(to);
                    query[a] = q.as_ptr().add(r * row + (head * group + h) * d);
                    h += 1;
                    if h == group {
                        h = 0;
                        r += 1;
                    }
                }
                limits.push(limit);
                queries.push(query);
            }
            // The keys lead: one block of sixteen is read by every tile of the
            // piece while it is still in the L1 cache.
            for first in (from..to).step_by(16) {
                // The next block of keys and values is requested while this
                // one is read: a tile that meets a line still in memory
                // waits for it.
                #[cfg(target_arch = "aarch64")]
                for index in first + 16..(first + 32).min(to) {
                    for line in 0..d / 16 {
                        prefetch(key.add(index * d + line * 16));
                        prefetch(value.add(index * d + line * 16));
                    }
                }
                let mut keys = [[std::ptr::null(); 4]; 4];
                let mut values = [[std::ptr::null(); 4]; 4];
                for t in 0..4 {
                    let index = |b: usize| (first + t * 4 + b).min(to - 1) * d;
                    keys[t] = core::array::from_fn(|b| key.add(index(b)));
                    values[t] = core::array::from_fn(|b| value.add(index(b)));
                }
                for tile in 0..tiles {
                    let limit = &limits[tile];
                    if first >= *limit.iter().max().unwrap() {
                        continue;
                    }
                    let mut scores = [[[0f32; 4]; 4]; 4];
                    for (t, scores) in scores.iter_mut().enumerate() {
                        decode_neon::tile_scores(
                            queries[tile],
                            keys[t],
                            d,
                            self.softmax_scale,
                            scores,
                        );
                        // A lane does not see the keys at or past the end of
                        // its own row.
                        let first_key = first + t * 4;
                        for (a, scores) in scores.iter_mut().enumerate() {
                            let visible = limit[a].saturating_sub(first_key);
                            if visible < 4 {
                                for score in scores.iter_mut().skip(visible) {
                                    *score = f32::NEG_INFINITY;
                                }
                            }
                        }
                    }
                    let state = tile * 4;
                    decode_neon::block_step(
                        &scores,
                        (&mut max[state..state + 4]).try_into().unwrap(),
                        (&mut sum[state..state + 4]).try_into().unwrap(),
                        d,
                        &values,
                        acc.as_mut_ptr().add(state * d),
                    );
                }
            }
        }
        piece
    }

    #[allow(
        dead_code,
        reason = "CPU fallback is reserved for explicit diagnostic mode."
    )]
    pub(super) fn cpu(
        owner: Backend,
        query_heads: usize,
        kv_heads: usize,
        dimension: usize,
        tile: usize,
    ) -> Self {
        Self {
            cache: Mutex::new(None),
            rk3562_cache: None,
            cpu_cache: Some(Mutex::new(CpuKvCache::default())),
            query_heads,
            kv_heads,
            dimension,
            tile,
            lut_exp: false,
            softmax_scale: (dimension as f32).sqrt().recip(),
            owner,
        }
    }

    pub(super) fn rk3562(
        owner: Backend,
        context: *mut rk_npu_ctx,
        capacity: usize,
        query_heads: usize,
        kv_heads: usize,
        dimension: usize,
        softmax_scale: f32,
        tile: usize,
    ) -> Result<Self> {
        ensure!(
            capacity <= i32::MAX as usize,
            "RK3562 KV capacity is too large"
        );
        // The current RK3562 cache implementation is validated on IOMMU
        // domain 0. Keep projection weights in their normal per-backend
        // domains, and give the Attention cache a dedicated domain-0 handle.
        let domain = Handle::new(
            unsafe { rk_npu_iommu_domain_create(context, 0) },
            rk_npu_iommu_domain_free,
            "RK3562 Attention IOMMU domain",
        )?;
        let raw = unsafe {
            rk_npu_rk3562_kv_cache_create(
                domain.raw,
                capacity as i32,
                kv_heads.try_into()?,
                dimension.try_into()?,
            )
        };
        let cache = Handle::new(raw, rk_npu_rk3562_kv_cache_free, "RK3562 GQA KV cache")?;
        drop(domain); // the native cache retains the domain until it is freed
        Ok(Self {
            cache: Mutex::new(None),
            rk3562_cache: Some(Mutex::new(cache)),
            // Steps run on the CPU read K/V from this copy; see cpu_attention.
            cpu_cache: Some(Mutex::new(CpuKvCache::default())),
            query_heads,
            kv_heads,
            dimension,
            tile,
            lut_exp: false,
            softmax_scale,
            owner,
        })
    }

    pub(crate) fn seal_page(&self, page_index: usize) -> Result<AttentionPage> {
        ensure!(
            self.rk3562_cache.is_none(),
            "RK3562 GQA cache does not use paged KV"
        );
        let cache = self.cache.lock().unwrap();
        let cache = cache
            .as_ref()
            .expect("paged attention requires native KV cache");
        let mut raw = ptr::null_mut();
        let rc =
            unsafe { rk_npu_attention_f16_page_seal(cache.raw, page_index.try_into()?, &mut raw) };
        if rc == RK_NPU_ERR_NOMEM {
            return Err(PageSealNoMemory.into());
        }
        check(rc, "seal native KV page")?;
        let stripes = (self.tile / 32 * self.kv_heads) as u64;
        Ok(AttentionPage {
            metadata_bytes: stripes
                * (2 + if self.lut_exp {
                    self.dimension as u64 * 4
                } else {
                    0
                }),
            handle: Handle::new(raw, rk_npu_attention_f16_page_free, "KV page")?,
            _owner: self.owner.clone(),
        })
    }

    pub(crate) fn attach_pages(&self, pages: &[&AttentionPage]) -> Result<()> {
        ensure!(
            self.rk3562_cache.is_none(),
            "RK3562 GQA cache does not use paged KV"
        );
        let cache = self.cache.lock().unwrap();
        let cache = cache
            .as_ref()
            .expect("paged attention requires native KV cache");
        let handles: Vec<_> = pages.iter().map(|p| p.handle.raw.cast_const()).collect();
        check(
            unsafe {
                rk_npu_attention_f16_cache_attach_pages(
                    cache.raw,
                    handles.as_ptr(),
                    handles.len().try_into()?,
                )
            },
            "attach native KV pages",
        )
    }

    pub(crate) fn trim_reservation(&self) -> Result<()> {
        ensure!(
            self.rk3562_cache.is_none(),
            "RK3562 GQA cache does not use paged KV"
        );
        let cache = self.cache.lock().unwrap();
        let cache = cache
            .as_ref()
            .expect("paged attention requires native KV cache");
        check(
            unsafe { rk_npu_attention_f16_cache_trim_reservation(cache.raw) },
            "return unused KV pages",
        )
    }

    pub fn truncate(&self, length: usize) -> Result<()> {
        if let Some(cache) = &self.rk3562_cache {
            ensure!(
                length <= i32::MAX as usize,
                "invalid RK3562 KV prefix length"
            );
            if let Some(cpu) = &self.cpu_cache {
                // The native copy mirrors the tokens beyond the CPU attention
                // window only: while it holds no more than the new length
                // there is nothing to cut, and the cache rejects the call.
                // The host lock is released before the native one is taken,
                // the order `run` and `append` use.
                let beyond = {
                    let mut cpu = cpu.lock().unwrap();
                    ensure!(length <= cpu.length, "invalid CPU KV prefix length");
                    cpu.truncate(length, self.dimension);
                    if cpu.native_len > length {
                        cpu.native_len = length;
                        true
                    } else {
                        false
                    }
                };
                if !beyond {
                    return Ok(());
                }
            }
            return check(
                unsafe {
                    rk_npu_rk3562_kv_cache_truncate(cache.lock().unwrap().raw, length as i32)
                },
                "truncate RK3562 KV cache",
            );
        }
        if let Some(cpu) = &self.cpu_cache {
            let mut cpu = cpu.lock().unwrap();
            ensure!(length <= cpu.length, "invalid CPU KV prefix length");
            cpu.truncate(length, self.dimension);
            return Ok(());
        }
        let cache = self.cache.lock().unwrap();
        let cache = cache.as_ref().expect("native KV cache missing");
        ensure!(
            length <= i32::MAX as usize,
            "invalid native KV prefix length"
        );
        check(
            unsafe { rk_npu_attention_f16_cache_truncate(cache.raw, length as i32) },
            "truncate native KV cache",
        )
    }
    pub fn reset(&self) -> Result<()> {
        if let Some(cache) = &self.rk3562_cache {
            if let Some(cpu) = &self.cpu_cache {
                let mut cpu = cpu.lock().unwrap();
                cpu.clear();
            }
            return check(
                unsafe {
                    rk_npu_rk3562_kv_cache_load(
                        cache.lock().unwrap().raw,
                        0,
                        ptr::null(),
                        ptr::null(),
                    )
                },
                "reset RK3562 KV cache",
            );
        }
        if let Some(cpu) = &self.cpu_cache {
            let mut cpu = cpu.lock().unwrap();
            cpu.clear();
            return Ok(());
        }
        let cache = self.cache.lock().unwrap();
        let cache = cache.as_ref().expect("native KV cache missing");
        let b = self.owner.0.lock().unwrap();
        check(
            unsafe {
                rk_npu_attention_f16_cache_load(
                    b.context.raw,
                    cache.raw,
                    ptr::null(),
                    ptr::null(),
                    0,
                )
            },
            "reset native KV cache",
        )
    }
    pub fn bytes(&self) -> Result<u64> {
        if let Some(cache) = &self.rk3562_cache {
            let cache = cache.lock().unwrap();
            let capacity = unsafe { rk_npu_rk3562_kv_cache_capacity(cache.raw) };
            ensure!(capacity >= 0, "query RK3562 KV cache capacity failed");
            // The host copy behind the CPU attention steps is part of the bill.
            let host = self.cpu_cache.as_ref().map_or(0, |cpu| {
                let cpu = cpu.lock().unwrap();
                cpu.allocated_bytes()
            });
            return Ok(capacity as u64 * self.kv_heads as u64 * self.dimension as u64 * 4 + host);
        }
        if let Some(cpu) = &self.cpu_cache {
            let cpu = cpu.lock().unwrap();
            return Ok(cpu.allocated_bytes());
        }
        let cache = self.cache.lock().unwrap();
        let cache = cache.as_ref().expect("native KV cache missing");
        let mut info = rk_npu_attention_f16_cache_info::default();
        check(
            unsafe { rk_npu_attention_f16_cache_get_info(cache.raw, &mut info) },
            "native KV memory",
        )?;
        Ok(info.key_bytes + info.value_bytes + info.tail_bytes)
    }
    #[allow(dead_code, reason = "Used by continuous-batching models.")]
    pub(crate) fn batch_memory(&self) -> (u32, u64, u64) {
        if self.cpu_cache.is_some() || self.rk3562_cache.is_some() {
            return (self.owner.domain_id(), 0, 0);
        }
        let cache = self.cache.lock().unwrap();
        let cache = cache.as_ref().expect("native KV cache missing");
        let mut info = rk_npu_attention_f16_cache_info::default();
        check(
            unsafe { rk_npu_attention_f16_cache_get_info(cache.raw, &mut info) },
            "native KV memory",
        )
        .expect("live native KV cache");
        let prefix_rows = u64::from(info.capacity as u32 / 32 + 1) * self.kv_heads as u64;
        let totals = if !self.lut_exp {
            0
        } else {
            (prefix_rows + self.kv_heads as u64) * self.dimension as u64 * 4
        };
        let absmax = prefix_rows * 2 + 64;
        (self.owner.domain_id(), info.tail_bytes, totals + absmax)
    }

    pub fn reserve(&self, capacity: usize) -> Result<()> {
        if let Some(cache) = &self.rk3562_cache {
            let b = self.owner.0.lock().unwrap();
            ensure!(
                capacity <= b.options.context,
                "RK3562 GQA context capacity exceeded"
            );
            let aligned = capacity.div_ceil(32) * 32;
            ensure!(
                aligned <= i32::MAX as usize,
                "RK3562 KV capacity is too large"
            );
            if let Some(cpu) = &self.cpu_cache {
                cpu.lock()
                    .unwrap()
                    .reserve(self.kv_heads, self.dimension, aligned);
            }
            return check(
                unsafe {
                    rk_npu_rk3562_kv_cache_reserve(cache.lock().unwrap().raw, aligned as i32)
                },
                "reserve RK3562 KV cache",
            );
        }
        if let Some(cpu) = &self.cpu_cache {
            let mut cpu = cpu.lock().unwrap();
            cpu.reserve(self.kv_heads, self.dimension, capacity);
            return Ok(());
        }
        let cache = self.cache.lock().unwrap();
        let cache = cache.as_ref().expect("native KV cache missing");
        let b = self.owner.0.lock().unwrap();
        ensure!(
            capacity <= b.options.context,
            "native GQA context capacity exceeded"
        );
        check(
            unsafe {
                rk_npu_attention_f16_cache_reserve(
                    b.context.raw,
                    cache.raw,
                    (capacity.div_ceil(32) * 32) as i32,
                )
            },
            "reserve native KV cache",
        )
    }
    /// Append already projected/normalized/rotated KV without computing QK/PV.
    pub fn append(&self, k: &[f32], v: &[f32], rows: usize, position: usize) -> Result<()> {
        if let Some(cache) = &self.rk3562_cache {
            let (kh, d) = (self.kv_heads, self.dimension);
            ensure!(
                rows > 0 && position.checked_add(rows).is_some(),
                "invalid RK3562 KV append length"
            );
            ensure!(
                k.len() == rows * kh * d && v.len() == rows * kh * d,
                "RK3562 KV append shape mismatch"
            );
            let cache = cache.lock().unwrap();
            let current = unsafe { rk_npu_rk3562_kv_cache_length(cache.raw) };
            ensure!(
                current >= 0 && current as usize == position,
                "RK3562 KV cache position mismatch: current={current}, expected={position}"
            );
            let mut khalf = vec![0u16; rows * kh * d];
            let mut vhalf = vec![0u16; rows * kh * d];
            for h in 0..kh {
                for r in 0..rows {
                    for j in 0..d {
                        let src = (r * kh + h) * d + j;
                        let dst = (h * rows + r) * d + j;
                        khalf[dst] = f16::from_f32(k[src]).to_bits();
                        vhalf[dst] = f16::from_f32(v[src]).to_bits();
                    }
                }
            }
            if let Some(cpu) = &self.cpu_cache {
                let mut cpu = cpu.lock().unwrap();
                cpu.append(k, v, rows, position, kh, d)?;
            }
            check(
                unsafe {
                    rk_npu_rk3562_kv_cache_append(
                        cache.raw,
                        rows.try_into()?,
                        khalf.as_ptr(),
                        vhalf.as_ptr(),
                    )
                },
                "append RK3562 KV",
            )?;
            if let Some(cpu) = &self.cpu_cache {
                cpu.lock().unwrap().native_len = position + rows;
            }
            return Ok(());
        }
        if let Some(cpu) = &self.cpu_cache {
            let mut cpu = cpu.lock().unwrap();
            return cpu.append(k, v, rows, position, self.kv_heads, self.dimension);
        }
        let cache = self.cache.lock().unwrap();
        let cache = cache.as_ref().expect("native KV cache missing");
        let mut b = self.owner.0.lock().unwrap();
        self.append_impl(&mut b, k, v, rows, position, &cache)
    }
    fn append_impl(
        &self,
        b: &mut BackendInner,
        k: &[f32],
        v: &[f32],
        rows: usize,
        position: usize,
        cache: &Handle<rk_npu_attention_f16_cache>,
    ) -> Result<()> {
        let (kh, d) = (self.kv_heads, self.dimension);
        ensure!(
            rows > 0 && rows <= b.options.chunk && position + rows <= b.options.context,
            "native KV append capacity exceeded"
        );
        ensure!(
            k.len() == rows * kh * d && v.len() == rows * kh * d,
            "native KV append shape mismatch"
        );
        let mut info = rk_npu_attention_f16_cache_info::default();
        check(
            unsafe { rk_npu_attention_f16_cache_get_info(cache.raw, &mut info) },
            "native KV position",
        )?;
        ensure!(
            info.length as usize == position,
            "native KV cache position mismatch"
        );
        let work = b.attention.as_mut().unwrap();
        for h in 0..kh {
            for r in 0..rows {
                let source = (r * kh + h) * d;
                let target = (h * rows + r) * d;
                pack_half(&k[source..source + d], &mut work.k[target..target + d]);
                pack_half(&v[source..source + d], &mut work.v[target..target + d]);
            }
        }
        check(
            unsafe {
                rk_npu_attention_f16_cache_append(
                    b.context.raw,
                    cache.raw,
                    work.k.as_ptr(),
                    work.v.as_ptr(),
                    rows as i32,
                )
            },
            "append native KV",
        )?;
        Ok(())
    }
    pub fn run(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        rows: usize,
        position: usize,
    ) -> Result<()> {
        if let Some(cache) = &self.rk3562_cache {
            let (qh, kh, d) = (self.query_heads, self.kv_heads, self.dimension);
            let q_width = qh * d;
            let kv_width = kh * d;
            let chunk = self.owner.0.lock().unwrap().options.chunk;
            ensure!(
                rows > 0 && rows <= chunk && position.checked_add(rows).is_some(),
                "RK3562 GQA context capacity exceeded"
            );
            ensure!(
                q.len() >= rows * q_width
                    && output.len() >= rows * q_width
                    && k.len() >= rows * kv_width
                    && v.len() >= rows * kv_width,
                "RK3562 GQA input/output shape mismatch"
            );
            // The host copy holds every K/V row.  A short step is computed on
            // the CPU from it; a long one first tops the native cache up from
            // it, because the CPU steps did not feed the native cache.
            let mut top_up: Vec<(Vec<u16>, Vec<u16>)> = Vec::new();
            if let Some(host) = &self.cpu_cache {
                let mut host = host.lock().unwrap();
                host.append(
                    &k[..rows * kv_width],
                    &v[..rows * kv_width],
                    rows,
                    position,
                    kh,
                    d,
                )?;
                if cpu_attention(rows, position) {
                    self.cpu_causal(&host, q, output, rows, position);
                    return Ok(());
                }
                for first in (host.native_len..position).step_by(chunk) {
                    let count = chunk.min(position - first);
                    let mut khalf = vec![0u16; count * kv_width];
                    let mut vhalf = vec![0u16; count * kv_width];
                    for h in 0..kh {
                        let dst = h * count * d;
                        let src = first * d;
                        for (target, value) in khalf[dst..dst + count * d]
                            .iter_mut()
                            .zip(&host.key[h][src..src + count * d])
                        {
                            *target = f16::from_f32(*value).to_bits();
                        }
                        for (target, value) in vhalf[dst..dst + count * d]
                            .iter_mut()
                            .zip(&host.value[h][src..src + count * d])
                        {
                            *target = f16::from_f32(*value).to_bits();
                        }
                    }
                    top_up.push((khalf, vhalf));
                }
            }
            let cache = cache.lock().unwrap();
            if let Some(host) = &self.cpu_cache {
                let mut appended = host.lock().unwrap().native_len;
                for (khalf, vhalf) in &top_up {
                    let count = khalf.len() / kv_width;
                    check(
                        unsafe {
                            rk_npu_rk3562_kv_cache_append(
                                cache.raw,
                                count.try_into()?,
                                khalf.as_ptr(),
                                vhalf.as_ptr(),
                            )
                        },
                        "append RK3562 KV",
                    )?;
                    appended += count;
                    host.lock().unwrap().native_len = appended;
                }
            }
            let current = unsafe { rk_npu_rk3562_kv_cache_length(cache.raw) };
            ensure!(
                current >= 0 && current as usize == position,
                "RK3562 KV cache position mismatch: current={current}, expected={position}"
            );
            let mut qhalf = vec![0u16; rows * q_width];
            let mut khalf = vec![0u16; rows * kv_width];
            let mut vhalf = vec![0u16; rows * kv_width];
            let mut out_heads_first = vec![0f32; rows * q_width];
            for h in 0..qh {
                for r in 0..rows {
                    for j in 0..d {
                        qhalf[(h * rows + r) * d + j] =
                            f16::from_f32(q[(r * qh + h) * d + j]).to_bits();
                    }
                }
            }
            for h in 0..kh {
                for r in 0..rows {
                    for j in 0..d {
                        let dst = (h * rows + r) * d + j;
                        let src = (r * kh + h) * d + j;
                        khalf[dst] = f16::from_f32(k[src]).to_bits();
                        vhalf[dst] = f16::from_f32(v[src]).to_bits();
                    }
                }
            }
            check(
                unsafe {
                    rk_npu_rk3562_kv_cache_append_run(
                        cache.raw,
                        qh.try_into()?,
                        rows.try_into()?,
                        qhalf.as_ptr(),
                        rows.try_into()?,
                        khalf.as_ptr(),
                        vhalf.as_ptr(),
                        self.softmax_scale,
                        position.try_into()?,
                        ptr::null(),
                        out_heads_first.as_mut_ptr(),
                    )
                },
                "RK3562 NPU GQA Attention",
            )?;
            if let Some(host) = &self.cpu_cache {
                host.lock().unwrap().native_len = position + rows;
            }
            for h in 0..qh {
                for r in 0..rows {
                    let src = (h * rows + r) * d;
                    let dst = (r * qh + h) * d;
                    output[dst..dst + d].copy_from_slice(&out_heads_first[src..src + d]);
                }
            }
            return Ok(());
        }
        if let Some(cpu) = &self.cpu_cache {
            let (qh, kh, d) = (self.query_heads, self.kv_heads, self.dimension);
            let q_width = qh * d;
            let kv_width = kh * d;
            ensure!(
                rows > 0
                    && q.len() >= rows * q_width
                    && output.len() >= rows * q_width
                    && k.len() >= rows * kv_width
                    && v.len() >= rows * kv_width,
                "CPU GQA input/output shape mismatch"
            );
            let mut cache = cpu.lock().unwrap();
            ensure!(cache.length == position, "CPU KV cache position mismatch");
            cache.append(k, v, rows, position, kh, d)?;
            let group = qh / kh;
            let scale = 1.0f32 / (d as f32).sqrt();
            let mut scores = Vec::with_capacity(position + rows);
            for r in 0..rows {
                let length = position + r + 1;
                scores.resize(length, 0.0);
                for head in 0..qh {
                    let kv_head = head / group;
                    let query = &q[r * q_width + head * d..r * q_width + (head + 1) * d];
                    let mut max_score = f32::NEG_INFINITY;
                    for (idx, score) in scores.iter_mut().enumerate() {
                        let dot: f32 = query
                            .iter()
                            .zip(&cache.key[kv_head][idx * d..(idx + 1) * d])
                            .map(|(a, b)| a * b)
                            .sum();
                        *score = dot * scale;
                        max_score = max_score.max(*score);
                    }
                    let mut denom = 0.0;
                    for score in &mut scores {
                        *score = (*score - max_score).exp();
                        denom += *score;
                    }
                    let out = &mut output[r * q_width + head * d..r * q_width + (head + 1) * d];
                    out.fill(0.0);
                    for (idx, &score) in scores.iter().enumerate() {
                        let weight = score / denom;
                        for (j, value) in out.iter_mut().enumerate() {
                            *value += weight * cache.value[kv_head][idx * d + j];
                        }
                    }
                }
            }
            return Ok(());
        }
        let cache = self.cache.lock().unwrap();
        let cache = cache.as_ref().expect("native KV cache missing");
        let owner = self.owner.execution();
        let mut b = owner.0.lock().unwrap();
        let (qh, kh, d) = (self.query_heads, self.kv_heads, self.dimension);
        ensure!(
            rows > 0 && rows <= b.options.chunk && position + rows <= b.options.context,
            "native GQA context capacity exceeded"
        );
        ensure!(
            q.len() >= rows * qh * d
                && output.len() >= rows * qh * d
                && k.len() >= rows * kh * d
                && v.len() >= rows * kh * d,
            "attention input/output shape mismatch"
        );
        self.append_impl(
            &mut b,
            &k[..rows * kh * d],
            &v[..rows * kh * d],
            rows,
            position,
            &cache,
        )?;
        let context = b.context.raw;
        let work = b.attention.as_mut().unwrap();
        let step = work.config.max_query_rows as usize;
        for offset in (0..rows).step_by(step) {
            let m = step.min(rows - offset);
            for h in 0..qh {
                for r in 0..m {
                    let source = ((offset + r) * qh + h) * d;
                    let target = (h * m + r) * d;
                    pack_half(&q[source..source + d], &mut work.q[target..target + d]);
                }
            }
            check(
                unsafe {
                    rk_npu_attention_f16_run(
                        context,
                        work.workspace.raw,
                        cache.raw,
                        work.q.as_ptr(),
                        m as i32,
                        (position + offset) as i32,
                        work.output.as_mut_ptr(),
                        ptr::null_mut(),
                        ptr::null(),
                    )
                },
                "native GQA run",
            )?;
            for h in 0..qh {
                for r in 0..m {
                    let target = ((offset + r) * qh + h) * d;
                    let source = (h * m + r) * d;
                    output[target..target + d].copy_from_slice(&work.output[source..source + d]);
                }
            }
        }
        Ok(())
    }
}
