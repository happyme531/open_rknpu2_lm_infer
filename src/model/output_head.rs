//! Shared output projection. Models choose tied/explicit weights, normalization,
//! output scaling and when to prepare row counts; this owns only the projection.
use super::{
    ModelOptions,
    checkpoint::{QuantLoader, Tensor},
    cpu::Cpu,
    head_w8::HeadW8,
};
use crate::npu::{Backend, Linear};
use anyhow::{Result, ensure};
use std::sync::Arc;

enum Weights {
    Quantized {
        backend: Backend,
        linear: Linear,
        bits: u32,
    },
    Floating(Tensor),
}

pub(crate) struct OutputHead {
    weights: Weights,
    int8_copy: Option<HeadW8>,
    width: usize,
    vocab: usize,
}

impl OutputHead {
    pub fn quantized(
        options: &ModelOptions,
        domain: u32,
        loader: &Arc<QuantLoader>,
        cpu: &Cpu,
        vocab: usize,
        width: usize,
    ) -> Result<Self> {
        let backend = Backend::new(options, domain)?;
        let matrix = cpu.pool.install(|| loader.load("lm_head", vocab, width))?;
        let bits = matrix.bits;
        let reload = loader.clone();
        let pool = cpu.pool.clone();
        let linear = backend.load(
            matrix,
            Some(Box::new(move || {
                pool.install(|| reload.load("lm_head", vocab, width))
            })),
        )?;
        Ok(Self {
            weights: Weights::Quantized {
                backend,
                linear,
                bits,
            },
            int8_copy: None,
            width,
            vocab,
        })
    }

    pub fn floating(tensor: Tensor, vocab: usize, width: usize) -> Result<Self> {
        tensor.require_shape(&[vocab, width], "lm_head")?;
        ensure!(tensor.floating(), "lm_head must be BF16/F16/F32");
        Ok(Self {
            weights: Weights::Floating(tensor),
            int8_copy: None,
            width,
            vocab,
        })
    }

    /// Keeps a symmetric per-row INT8 copy of a floating head on the NPU.
    /// A quantized head already runs on the NPU and is left alone.
    pub fn enable_int8_copy(&mut self, backend: &Backend) -> Result<()> {
        if let Weights::Floating(tensor) = &self.weights {
            self.int8_copy = Some(HeadW8::new(
                backend,
                tensor.clone(),
                self.vocab,
                self.width,
            )?);
        }
        Ok(())
    }

    /// Projects one row with the INT8 copy of a floating head and returns
    /// true, or false when there is no such copy.
    pub fn run_int8(&mut self, cpu: &Cpu, input: &[f32], output: &mut [f32]) -> Result<bool> {
        match &mut self.int8_copy {
            Some(copy) => copy.run(cpu, input, output).map(|()| true),
            None => Ok(false),
        }
    }

    pub fn backend(&self) -> Option<&Backend> {
        match &self.weights {
            Weights::Quantized { backend, .. } => Some(backend),
            Weights::Floating(_) => None,
        }
    }

    pub fn bits(&self) -> Option<u32> {
        match &self.weights {
            Weights::Quantized { bits, .. } => Some(*bits),
            Weights::Floating(_) => None,
        }
    }

    /// True while an INT8 copy of a floating head projects the logits.
    pub fn has_int8_copy(&self) -> bool {
        self.int8_copy.is_some()
    }

    #[cfg(any(
        feature = "model-qwen3",
        feature = "model-llama",
        feature = "model-granite",
        feature = "backend-qwen35"
    ))]
    pub fn prepare(&self, rows: usize) -> Result<()> {
        if let Some(backend) = self.backend() {
            backend.prepare(rows)?;
        }
        Ok(())
    }

    pub fn run(&self, cpu: &Cpu, input: &[f32], output: &mut [f32], rows: usize) -> Result<()> {
        ensure!(
            input.len() == rows * self.width && output.len() == rows * self.vocab,
            "lm_head shape mismatch"
        );
        match &self.weights {
            Weights::Quantized {
                backend, linear, ..
            } => {
                linear.run(input, output, rows)?;
                if linear.compression_enabled() {
                    crate::npu::release_compression_scratch(std::iter::once(backend));
                }
                Ok(())
            }
            Weights::Floating(tensor) => {
                for (x, y) in input.chunks(self.width).zip(output.chunks_mut(self.vocab)) {
                    cpu.dense_head(tensor, x, y);
                }
                Ok(())
            }
        }
    }
}
