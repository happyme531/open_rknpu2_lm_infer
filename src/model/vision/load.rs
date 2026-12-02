use crate::{
    layers::layer_norm::LayerNorm,
    model::{ModelOptions, VisionDtype, checkpoint::TensorStore},
    npu::{Activation, Backend, FloatBackend, FloatLinear},
};
use anyhow::{Context, Result};
use serde_json::Value;

pub(super) fn dimension(v: &Value, key: &str) -> Result<usize> {
    v[key]
        .as_u64()
        .and_then(|x| usize::try_from(x).ok())
        .filter(|x| *x > 0)
        .with_context(|| format!("invalid vision {key}"))
}
pub(super) fn norm(store: &TensorStore, name: &str, width: usize) -> Result<LayerNorm> {
    let w = store.get(&format!("{name}.weight"))?;
    let b = store.get(&format!("{name}.bias"))?;
    w.require_shape(&[width], name)?;
    b.require_shape(&[width], name)?;
    Ok(LayerNorm {
        weight: w.floats()?,
        bias: b.floats()?,
        epsilon: 1e-6,
    })
}
pub(super) fn linear(
    store: &TensorStore,
    b: &FloatBackend,
    name: &str,
    k: usize,
    n: usize,
    activation: Activation,
) -> Result<FloatLinear> {
    projection(store, b, name, &[n, k], activation)
}

pub(super) fn projection(
    store: &TensorStore,
    b: &FloatBackend,
    name: &str,
    shape: &[usize],
    activation: Activation,
) -> Result<FloatLinear> {
    let n = shape[0];
    let k = shape[1..].iter().product();
    let w = store.get(&format!("{name}.weight"))?;
    let bias = store.get(&format!("{name}.bias"))?;
    w.require_shape(shape, name)?;
    bias.require_shape(&[n], name)?;
    b.load_with_activation(&w.floats()?, &bias.floats()?, k, n, activation)
}
pub(super) fn float_backend(
    options: &ModelOptions,
    domain: u32,
) -> Result<(Backend, FloatBackend)> {
    let mut options = options.clone();
    options.chunk = 128;
    let device = Backend::new(&options, domain)?;
    let backend = match options.vision_dtype {
        VisionDtype::Fp16 => FloatBackend::fp16_storage(device.clone()),
        VisionDtype::Fp32 => FloatBackend::new(device.clone()),
    };
    Ok((device, backend))
}
