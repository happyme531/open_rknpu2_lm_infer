//! INT8 copy of a floating output head (enabled by default; OPEN_RKNPU2_LM_INFER_HEAD_W8=0 disables it).
//!
//! A floating head is projected row by row on the CPU, which streams its
//! BF16 weights from memory for every step.  A symmetric per-row INT8 copy
//! of the same weights lets the NPU do the step instead. The copy slightly
//! changes logits. Set OPEN_RKNPU2_LM_INFER_HEAD_W8=0 to use the floating
//! head; set it to `debug` to compare both heads' greedy tokens and report
//! differences.
use super::{checkpoint::Tensor, cpu::Cpu};
use crate::npu::{Backend, Linear, QuantMatrix};
use anyhow::{Result, ensure};
use rayon::prelude::*;

pub(crate) struct HeadW8 {
    linear: Linear,
    exact: Tensor,
    vocab: usize,
    width: usize,
    debug: bool,
    tokens: usize,
    different: usize,
}

/// Rows of the floating weights in one quantization task.
const ROW_BLOCK: usize = 64;

/// Whether to use the copy. It is enabled unless
/// OPEN_RKNPU2_LM_INFER_HEAD_W8 is exactly `0`; `debug` also counts
/// greedy-token differences from the floating head.
pub(crate) fn requested() -> bool {
    enabled(std::env::var_os("OPEN_RKNPU2_LM_INFER_HEAD_W8").as_deref())
}

fn enabled(value: Option<&std::ffi::OsStr>) -> bool {
    value.map_or(true, |value| value != "0")
}

#[cfg(test)]
mod tests {
    use super::enabled;
    use std::ffi::OsStr;

    #[test]
    fn w8_head_is_enabled_by_default_and_can_be_disabled() {
        assert!(enabled(None));
        assert!(enabled(Some(OsStr::new("1"))));
        assert!(enabled(Some(OsStr::new("debug"))));
        assert!(enabled(Some(OsStr::new(""))));
        assert!(!enabled(Some(OsStr::new("0"))));
    }
}

/// Symmetric per-row INT8 codes laid out [input][row], as the packed runner
/// takes them, with the scale of every row.
fn quantize(tensor: &Tensor, rows: usize, width: usize) -> Result<(Vec<i8>, Vec<f32>)> {
    use safetensors::Dtype;
    let bytes = tensor.data();
    let bf16 = tensor.dtype == Dtype::BF16;
    let f16 = tensor.dtype == Dtype::F16;
    ensure!(
        bf16 || f16 || tensor.dtype == Dtype::F32,
        "the INT8 head copy needs a BF16, F16 or F32 head"
    );
    let read = |index: usize| -> f32 {
        let half = u16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]]);
        if bf16 {
            half::bf16::from_bits(half).to_f32()
        } else if f16 {
            half::f16::from_bits(half).to_f32()
        } else {
            f32::from_le_bytes([
                bytes[4 * index],
                bytes[4 * index + 1],
                bytes[4 * index + 2],
                bytes[4 * index + 3],
            ])
        }
    };
    let mut codes = vec![0i8; width * rows];
    let mut scales = vec![0f32; rows];
    let blocks: Vec<_> = (0..rows)
        .step_by(ROW_BLOCK)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|first| -> Result<(usize, Vec<i8>, Vec<f32>)> {
            let count = ROW_BLOCK.min(rows - first);
            let mut block = vec![0i8; count * width];
            let mut block_scales = Vec::with_capacity(count);
            for r in 0..count {
                let row = first + r;
                let mut max_abs = 0f32;
                for k in 0..width {
                    let value = read(row * width + k);
                    ensure!(value.is_finite(), "nonfinite floating head weight");
                    max_abs = max_abs.max(value.abs());
                }
                let scale = if max_abs > 0.0 {
                    f64::from(max_abs) / 127.0
                } else {
                    1.0
                };
                let inverse = 1.0 / scale;
                for k in 0..width {
                    let code = (f64::from(read(row * width + k)) * inverse)
                        .round()
                        .clamp(-127.0, 127.0) as i32 as i8;
                    block[r * width + k] = code;
                }
                block_scales.push(scale as f32);
            }
            Ok((count, block, block_scales))
        })
        .collect::<Result<Vec<_>>>()?;
    for (first, (count, block, block_scales)) in (0..rows).step_by(ROW_BLOCK).zip(blocks) {
        scales[first..first + count].copy_from_slice(&block_scales);
        for k in 0..width {
            for r in 0..count {
                codes[k * rows + first + r] = block[r * width + k];
            }
        }
    }
    Ok((codes, scales))
}

impl HeadW8 {
    pub fn new(backend: &Backend, exact: Tensor, vocab: usize, width: usize) -> Result<Self> {
        let (codes, scales) = quantize(&exact, vocab, width)?;
        let linear = backend.load(
            QuantMatrix {
                bits: 8,
                k: width,
                n: vocab,
                codes,
                scales,
            },
            None,
        )?;
        Ok(Self {
            linear,
            exact,
            vocab,
            width,
            debug: std::env::var_os("OPEN_RKNPU2_LM_INFER_HEAD_W8")
                .is_some_and(|value| value == "debug"),
            tokens: 0,
            different: 0,
        })
    }

    /// Writes the logits of one input row into `output`.
    pub fn run(&mut self, cpu: &Cpu, input: &[f32], output: &mut [f32]) -> Result<()> {
        ensure!(
            input.len() == self.width && output.len() == self.vocab,
            "lm_head shape mismatch"
        );
        self.linear.run(input, output, 1)?;
        if self.debug {
            // The sampler keeps the first of equal logits.
            let argmax = |logits: &[f32]| {
                logits
                    .iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |best, (n, &value)| {
                        if value > best.1 { (n, value) } else { best }
                    })
                    .0
            };
            let approximate = argmax(output);
            let mut reference = vec![0f32; self.vocab];
            cpu.dense_head(&self.exact, input, &mut reference);
            self.tokens += 1;
            if argmax(&reference) != approximate {
                self.different += 1;
            }
            if self.tokens.is_multiple_of(64) {
                eprintln!(
                    "head w8: {} tokens, {} with another greedy token than the floating head",
                    self.tokens, self.different
                );
            }
        }
        Ok(())
    }
}
