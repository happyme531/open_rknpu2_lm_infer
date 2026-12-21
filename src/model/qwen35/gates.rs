//! W8A8 side of the split GDN input projection.
use crate::model::checkpoint::QuantLoader;
use anyhow::Result;

pub(super) struct Gates {
    k: usize,
    packed: Vec<i8>,
    scales: Vec<f32>,
}

impl Gates {
    /// Called with the QKV, Z, a and b modules in decoder order. Leave other
    /// checkpoint layouts to the general projection loader.
    pub(super) fn load(
        loader: &QuantLoader,
        modules: &[(String, usize)],
        k: usize,
    ) -> Result<Option<Self>> {
        let [_, _, (a, 32), (b, 32)] = modules else {
            return Ok(None);
        };
        if !matches!(k, 2048 | 2560) {
            return Ok(None);
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod")
            && std::env::var("RK_NPU_W8A8_NPU_DEQUANT").as_deref() != Ok("1")
            && loader.quantized(a)
            && loader.quantized(b)
            && loader.bits(a)? == 8
            && loader.bits(b)? == 8
        {
            let a = loader.load(a, 32, k)?;
            let b = loader.load(b, 32, k)?;
            return Ok(Some(Self::pack(k, [&a, &b])));
        }
        Ok(None)
    }

    #[cfg(target_arch = "aarch64")]
    fn pack(k: usize, weights: [&crate::npu::QuantMatrix; 2]) -> Self {
        let mut packed = Vec::with_capacity(64 * k);
        let mut scales = Vec::with_capacity(64);
        for matrix in weights {
            // [K, 32] -> two panels of [K/4, 16, 4].
            for n in [0, 16] {
                for block in matrix.codes.chunks_exact(4 * 32) {
                    for j in n..n + 16 {
                        packed.extend([block[j], block[j + 32], block[j + 64], block[j + 96]]);
                    }
                }
            }
            scales.extend_from_slice(&matrix.scales);
        }
        Self { k, packed, scales }
    }

    #[cfg(not(target_arch = "aarch64"))]
    pub(super) fn run(&self, _: &[f32], _: &mut [f32]) {
        unreachable!("SDOT requires aarch64")
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn run(&self, input: &[f32], output: &mut [f32]) {
        assert!(output.len().is_multiple_of(64));
        let Self { k, packed, scales } = self;
        unsafe extern "C" {
            fn rknpu2_gdn_gates_w8(
                input: *const f32,
                packed: *const i8,
                scales: *const f32,
                output: *mut f32,
                rows: usize,
                k: i32,
            );
        }
        let rows = output.len() / 64;
        assert_eq!(input.len(), rows * k);
        // The loader checked dotprod and the two fixed matrix geometries.
        unsafe {
            rknpu2_gdn_gates_w8(
                input.as_ptr(),
                packed.as_ptr(),
                scales.as_ptr(),
                output.as_mut_ptr(),
                rows,
                *k as i32,
            );
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
#[test]
fn sdot_gates_match_per_token_w8a8_bits() {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return;
    }
    for k in [2048, 2560] {
        let matrix = |offset: usize| crate::npu::QuantMatrix {
            bits: 8,
            k,
            n: 32,
            codes: (0..k * 32)
                .map(|i| (i * 17 + i / 32 * 23 + offset) as i8)
                .collect(),
            scales: (0..32).map(|n| (n + offset) as f32 * 0.00017).collect(),
        };
        let a = matrix(1);
        let b = matrix(47);
        let gates = Gates::pack(k, [&a, &b]);
        let mut input: Vec<_> = (0..7 * k)
            .map(|i| ((i % 253) as f32 - 126.5) * (i / k) as f32)
            .collect();
        input[k] = 127.;
        let mut actual = vec![0.; 7 * 64];
        gates.run(&input, &mut actual);
        for (x, out) in input.chunks(k).zip(actual.chunks(64)) {
            let peak = x.iter().map(|v| v.abs()).fold(0., f32::max);
            let scale = if peak > 0. { peak / 127. } else { 1. };
            let q: Vec<_> = x
                .iter()
                .map(|v| (v * scale.recip()).round().clamp(-127., 127.) as i32)
                .collect();
            for (half, w) in out.chunks(32).zip([&a, &b]) {
                for (n, value) in half.iter().enumerate() {
                    let sum: i32 = q
                        .iter()
                        .zip(w.codes.chunks(32))
                        .map(|(x, row)| x * row[n] as i32)
                        .sum();
                    let expected = (sum as f32 * scale) * w.scales[n];
                    assert_eq!(value.to_bits(), expected.to_bits());
                }
            }
        }
    }
}
