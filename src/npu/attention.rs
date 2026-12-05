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
    key: Vec<f32>,
    value: Vec<f32>,
    /// Rows of K/V the native RK3562 cache holds.  It lags behind while the
    /// short-context steps run on the CPU, and is topped up from this copy
    /// before a step goes back to the NPU.
    native_len: usize,
}

/// The native RK3562 attention spends two blocking submits per query head on
/// a step.  The CPU takes the step while it stays cheaper than that.
pub(super) fn cpu_attention(rows: usize, position: usize) -> bool {
    // Each step touches `rows * (position + rows)` (query, key) rows.  A
    // prefill chunk costs the CPU threads about half a microsecond per such
    // row per layer, against some 45 us per query row per layer on the NPU;
    // a decode row is single-threaded and stays below 512 keys.
    if rows == 1 {
        position < 1 << 9
    } else {
        rows * (position + rows) <= 1 << 16
    }
}

/// Key rows per block of the CPU attention.  A block of K and of V rows
/// stays in the L1 cache while every query head reads it.
const KEY_BLOCK: usize = 16;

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
/// Dot products, softmax and weighted sums of the CPU attention steps over
/// the host KV cache.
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

    /// Writes `weights[t] = exp(scores[t] - max) / sum`, the stable softmax of
    /// one row, and returns the sum it divided by.
    ///
    /// # Safety
    /// `scores` and `weights` must have the same length.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn softmax(scores: &[f32], weights: &mut [f32]) -> f32 {
        unsafe {
            let length = scores.len();
            let (src, dst) = (scores.as_ptr(), weights.as_mut_ptr());
            let mut high = vdupq_n_f32(f32::NEG_INFINITY);
            let mut t = 0;
            while t + 4 <= length {
                high = vmaxq_f32(high, vld1q_f32(src.add(t)));
                t += 4;
            }
            let mut max = vmaxvq_f32(high);
            for &score in &scores[t..] {
                max = max.max(score);
            }
            let shifted = vdupq_n_f32(max);
            let mut total = vdupq_n_f32(0.0);
            t = 0;
            while t + 4 <= length {
                let value = exp4(vsubq_f32(vld1q_f32(src.add(t)), shifted));
                vst1q_f32(dst.add(t), value);
                total = vaddq_f32(total, value);
                t += 4;
            }
            let mut sum = vaddvq_f32(total);
            for i in t..length {
                let value = (scores[i] - max).exp();
                weights[i] = value;
                sum += value;
            }
            let inverse = 1.0 / sum;
            let inverse4 = vdupq_n_f32(inverse);
            t = 0;
            while t + 4 <= length {
                vst1q_f32(dst.add(t), vmulq_f32(vld1q_f32(dst.add(t)), inverse4));
                t += 4;
            }
            for weight in &mut weights[t..] {
                *weight *= inverse;
            }
            sum
        }
    }

    /// Writes `scores[t] = scale * dot(q, keys[t * stride..][..d])` with `d` a
    /// multiple of 16.
    ///
    /// # Safety
    /// `q` must cover `d` floats and `keys` at least
    /// `(scores.len() - 1) * stride + d`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scores(
        q: &[f32],
        keys: &[f32],
        stride: usize,
        scale: f32,
        scores: &mut [f32],
    ) {
        unsafe {
            let d = q.len();
            let (q, keys) = (q.as_ptr(), keys.as_ptr());
            for (t, score) in scores.iter_mut().enumerate() {
                let key = keys.add(t * stride);
                let mut sum = vdupq_n_f32(0.0);
                let mut i = 0;
                // Blocks of 64 keep the query in registers across four lanes.
                while i + 64 <= d {
                    let qv: [float32x4_t; 16] =
                        core::array::from_fn(|r| vld1q_f32(q.add(i + r * 4)));
                    let mut a0 = vmulq_f32(qv[0], vld1q_f32(key.add(i)));
                    let mut a1 = vmulq_f32(qv[1], vld1q_f32(key.add(i + 4)));
                    let mut a2 = vmulq_f32(qv[2], vld1q_f32(key.add(i + 8)));
                    let mut a3 = vmulq_f32(qv[3], vld1q_f32(key.add(i + 12)));
                    for r in (4..16).step_by(4) {
                        a0 = vmlaq_f32(a0, qv[r], vld1q_f32(key.add(i + r * 4)));
                        a1 = vmlaq_f32(a1, qv[r + 1], vld1q_f32(key.add(i + (r + 1) * 4)));
                        a2 = vmlaq_f32(a2, qv[r + 2], vld1q_f32(key.add(i + (r + 2) * 4)));
                        a3 = vmlaq_f32(a3, qv[r + 3], vld1q_f32(key.add(i + (r + 3) * 4)));
                    }
                    sum = vaddq_f32(sum, vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
                    i += 64;
                }
                while i + 16 <= d {
                    let mut a0 = vmulq_f32(vld1q_f32(q.add(i)), vld1q_f32(key.add(i)));
                    for r in 1..4 {
                        a0 = vmlaq_f32(
                            a0,
                            vld1q_f32(q.add(i + r * 4)),
                            vld1q_f32(key.add(i + r * 4)),
                        );
                    }
                    sum = vaddq_f32(sum, a0);
                    i += 16;
                }
                let mut total = vaddvq_f32(sum);
                while i < d {
                    total += *q.add(i) * *key.add(i);
                    i += 1;
                }
                *score = total * scale;
            }
        }
    }

    /// Adds `sum_t weights[t] * values[t * stride..][..d]` to `out[..d]`, with
    /// `d` a multiple of 16.
    ///
    /// # Safety
    /// `values` must cover at least `(weights.len() - 1) * stride + out.len()`
    /// floats.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn weighted_sum(
        out: &mut [f32],
        values: &[f32],
        stride: usize,
        weights: &[f32],
    ) {
        unsafe {
            let d = out.len();
            let values = values.as_ptr();
            let mut i = 0;
            while i + 64 <= d {
                let mut acc: [float32x4_t; 16] =
                    core::array::from_fn(|r| vld1q_f32(out.as_ptr().add(i + r * 4)));
                for (t, &weight) in weights.iter().enumerate() {
                    let weight = vdupq_n_f32(weight);
                    let value = values.add(t * stride + i);
                    for (r, acc) in acc.iter_mut().enumerate() {
                        *acc = vmlaq_f32(*acc, weight, vld1q_f32(value.add(r * 4)));
                    }
                }
                for (r, acc) in acc.iter().enumerate() {
                    vst1q_f32(out.as_mut_ptr().add(i + r * 4), *acc);
                }
                i += 64;
            }
            while i + 16 <= d {
                let mut acc: [float32x4_t; 4] =
                    core::array::from_fn(|r| vld1q_f32(out.as_ptr().add(i + r * 4)));
                for (t, &weight) in weights.iter().enumerate() {
                    let weight = vdupq_n_f32(weight);
                    let value = values.add(t * stride + i);
                    for (r, acc) in acc.iter_mut().enumerate() {
                        *acc = vmlaq_f32(*acc, weight, vld1q_f32(value.add(r * 4)));
                    }
                }
                for (r, acc) in acc.iter().enumerate() {
                    vst1q_f32(out.as_mut_ptr().add(i + r * 4), *acc);
                }
                i += 16;
            }
            for (x, i) in out[i..].iter_mut().zip(i..) {
                let mut total = *x;
                for (t, &weight) in weights.iter().enumerate() {
                    total += weight * *values.add(t * stride + i);
                }
                *x = total;
            }
        }
    }
}

fn scalar_scores(
    query: &[f32],
    keys: &[f32],
    base: usize,
    width: usize,
    scores: &mut [f32],
    scale: f32,
) {
    for (idx, score) in scores.iter_mut().enumerate() {
        let key = &keys[idx * width + base..idx * width + base + query.len()];
        *score = query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale;
    }
}

fn scalar_weighted_sum(
    out: &mut [f32],
    values: &[f32],
    base: usize,
    width: usize,
    weights: &[f32],
) {
    for (idx, &weight) in weights.iter().enumerate() {
        let value = &values[idx * width + base..idx * width + base + out.len()];
        for (out, value) in out.iter_mut().zip(value) {
            *out += weight * value;
        }
    }
}

impl Attention {
    /// Rows of one step over the host copy of the KV cache, each row attending
    /// to the keys up to itself.  On RK3562 the native path spends two
    /// blocking NPU submits per query head on such a step.
    fn cpu_causal(
        &self,
        cache: &CpuKvCache,
        q: &[f32],
        output: &mut [f32],
        rows: usize,
        position: usize,
    ) {
        // The rows of a step only read the cache, so a prefill chunk spreads
        // them over the CPU threads; a decode row is too small to be worth a
        // wake-up.
        let row = self.query_heads * self.dimension;
        if rows > 1 {
            use rayon::prelude::*;
            output
                .par_chunks_mut(row)
                .zip(q.par_chunks(row))
                .enumerate()
                .for_each(|(r, (out, query))| self.cpu_row(cache, query, out, position + r + 1));
        } else {
            self.cpu_row(cache, &q[..row], &mut output[..row], position + 1);
        }
    }

    /// One query row of `length` keys.  The keys are walked in blocks that
    /// every head reads while they are still in the L1 cache.
    fn cpu_row(&self, cache: &CpuKvCache, q: &[f32], output: &mut [f32], length: usize) {
        let (qh, kh, d) = (self.query_heads, self.kv_heads, self.dimension);
        let width = kh * d;
        let group = qh / kh;
        let mut scores = vec![0f32; qh * length];
        let mut weights = vec![0f32; qh * length];
        let mut sums = vec![0f32; qh * d];
        let mut first = 0;
        while first < length {
            let count = KEY_BLOCK.min(length - first);
            for head in 0..qh {
                let base = head / group * d + first * width;
                let block = &mut scores[head * length..][first..first + count];
                #[cfg(target_arch = "aarch64")]
                // SAFETY: the cache holds `length` rows of `width` floats
                // and the query `d`, with `d` a multiple of 32.
                if d.is_multiple_of(16) {
                    unsafe {
                        decode_neon::scores(
                            &q[head * d..][..d],
                            &cache.key[base..],
                            width,
                            self.softmax_scale,
                            block,
                        );
                    }
                    continue;
                }
                scalar_scores(
                    &q[head * d..][..d],
                    &cache.key,
                    base,
                    width,
                    block,
                    self.softmax_scale,
                );
            }
            first += count;
        }
        for head in 0..qh {
            let scores = &scores[head * length..][..length];
            let weights = &mut weights[head * length..][..length];
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `scores` and `weights` hold `length` floats each.
            unsafe {
                decode_neon::softmax(scores, weights);
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut denom = 0.0;
                for (weight, score) in weights.iter_mut().zip(scores.iter()) {
                    *weight = (*score - max_score).exp();
                    denom += *weight;
                }
                for weight in weights.iter_mut() {
                    *weight /= denom;
                }
            }
        }
        let mut first = 0;
        while first < length {
            let count = KEY_BLOCK.min(length - first);
            for head in 0..qh {
                let base = head / group * d + first * width;
                let block = &weights[head * length + first..][..count];
                #[cfg(target_arch = "aarch64")]
                // SAFETY: as above; `block` holds `count` floats.
                if d.is_multiple_of(16) {
                    unsafe {
                        decode_neon::weighted_sum(
                            &mut sums[head * d..][..d],
                            &cache.value[base..],
                            width,
                            block,
                        );
                    }
                    continue;
                }
                scalar_weighted_sum(&mut sums[head * d..][..d], &cache.value, base, width, block);
            }
            first += count;
        }
        output[..qh * d].copy_from_slice(&sums);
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
                    let elements = length * self.kv_heads * self.dimension;
                    ensure!(elements <= cpu.key.len(), "invalid CPU KV prefix length");
                    cpu.key.truncate(elements);
                    cpu.value.truncate(elements);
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
            let elements = length * self.kv_heads * self.dimension;
            ensure!(elements <= cpu.key.len(), "invalid CPU KV prefix length");
            cpu.key.truncate(elements);
            cpu.value.truncate(elements);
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
                cpu.key.clear();
                cpu.value.clear();
                cpu.native_len = 0;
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
            cpu.key.clear();
            cpu.value.clear();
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
                (cpu.key.capacity() + cpu.value.capacity()) as u64
            }) * 4;
            return Ok(capacity as u64 * self.kv_heads as u64 * self.dimension as u64 * 4 + host);
        }
        if let Some(cpu) = &self.cpu_cache {
            let cpu = cpu.lock().unwrap();
            return Ok((cpu.key.capacity() + cpu.value.capacity()) as u64 * 4);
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
            return check(
                unsafe {
                    rk_npu_rk3562_kv_cache_reserve(cache.lock().unwrap().raw, aligned as i32)
                },
                "reserve RK3562 KV cache",
            );
        }
        if let Some(cpu) = &self.cpu_cache {
            let mut cpu = cpu.lock().unwrap();
            let elements = capacity * self.kv_heads * self.dimension;
            let key_extra = elements.saturating_sub(cpu.key.len());
            let value_extra = elements.saturating_sub(cpu.value.len());
            cpu.key.reserve(key_extra);
            cpu.value.reserve(value_extra);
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
                ensure!(
                    cpu.key.len() == position * kh * d,
                    "CPU KV cache position mismatch"
                );
                cpu.key.extend_from_slice(k);
                cpu.value.extend_from_slice(v);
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
            let width = self.kv_heads * self.dimension;
            ensure!(
                k.len() == rows * width && v.len() == rows * width,
                "CPU KV append shape mismatch"
            );
            ensure!(
                cpu.key.len() == position * width,
                "CPU KV cache position mismatch"
            );
            cpu.key.extend_from_slice(k);
            cpu.value.extend_from_slice(v);
            return Ok(());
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
                ensure!(
                    host.key.len() == position * kv_width,
                    "CPU KV cache position mismatch"
                );
                host.key.extend_from_slice(&k[..rows * kv_width]);
                host.value.extend_from_slice(&v[..rows * kv_width]);
                if cpu_attention(rows, position) {
                    self.cpu_causal(&host, q, output, rows, position);
                    return Ok(());
                }
                for first in (host.native_len..position).step_by(chunk) {
                    let count = chunk.min(position - first);
                    let mut khalf = vec![0u16; count * kv_width];
                    let mut vhalf = vec![0u16; count * kv_width];
                    for h in 0..kh {
                        for r in 0..count {
                            for j in 0..d {
                                let dst = (h * count + r) * d + j;
                                let src = ((first + r) * kh + h) * d + j;
                                khalf[dst] = f16::from_f32(host.key[src]).to_bits();
                                vhalf[dst] = f16::from_f32(host.value[src]).to_bits();
                            }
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
            ensure!(
                cache.key.len() == position * kv_width,
                "CPU KV cache position mismatch"
            );
            cache.key.extend_from_slice(&k[..rows * kv_width]);
            cache.value.extend_from_slice(&v[..rows * kv_width]);
            let group = qh / kh;
            let scale = 1.0f32 / (d as f32).sqrt();
            let mut scores = Vec::with_capacity(position + rows);
            for r in 0..rows {
                let length = position + r + 1;
                scores.resize(length, 0.0);
                for head in 0..qh {
                    let kv_head = head / group;
                    let query = &q[r * q_width + head * d..r * q_width + (head + 1) * d];
                    let key_base = kv_head * d;
                    let mut max_score = f32::NEG_INFINITY;
                    for (idx, score) in scores.iter_mut().enumerate() {
                        let offset = idx * kv_width + key_base;
                        let dot: f32 = query
                            .iter()
                            .zip(&cache.key[offset..offset + d])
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
                        let offset = idx * kv_width + key_base;
                        for j in 0..d {
                            out[j] += weight * cache.value[offset + j];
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
