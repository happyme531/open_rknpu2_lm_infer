//! Qwen3.5 ViT and spatial patch merger.
use super::{
    Block, Merger,
    encoder::EncodeContext,
    load::{dimension, float_backend, linear, norm, projection},
    storage::Element,
};
use crate::{
    model::{LinearShape, ModelOptions, checkpoint::TensorStore},
    npu::{Activation, Backend, FloatLinear},
    vision::{PreparedImage, math},
};
use anyhow::{Result, ensure};
use serde_json::Value;
use std::sync::atomic::Ordering;
/// Static projection shapes from the model configuration, without loading weights.
pub(super) fn tuning_shapes(root: &Value, rows: &[usize]) -> anyhow::Result<Vec<LinearShape>> {
    let c = config(root)?;
    let mut shapes = Vec::new();
    for &m in rows {
        anyhow::ensure!(
            m > 0 && m.is_multiple_of(4),
            "vision patch rows must be a positive multiple of four"
        );
        let h = c.hidden;
        for (name, rows, k, n, activation) in [
            ("patch", m, 1536, h, Activation::None),
            ("qkv", m, h, 3 * h, Activation::None),
            ("attention_output", m, h, h, Activation::None),
            ("mlp_up", m, h, c.intermediate, Activation::GeluTanh),
            ("mlp_down", m, c.intermediate, h, Activation::None),
            ("merger_fc1", m / 4, 4 * h, 4 * h, Activation::None),
            ("merger_fc2", m / 4, 4 * h, c.out, Activation::None),
        ] {
            shapes.push(LinearShape {
                name,
                rows,
                k,
                n,
                activation,
            });
        }
    }
    Ok(shapes)
}

struct Config {
    hidden: usize,
    intermediate: usize,
    heads: usize,
    depth: usize,
    side: usize,
    out: usize,
}
pub(super) struct Weights {
    config: Config,
    patch: FloatLinear,
    position: Vec<f32>,
    blocks: Vec<Block>,
    merger: Merger,
    pub(super) backend: Backend,
}

fn config(root: &Value) -> Result<Config> {
    let v = &root["vision_config"];
    ensure!(
        v["patch_size"] == 16
            && v["spatial_merge_size"] == 2
            && v["temporal_patch_size"] == 2
            && v["in_channels"] == 3
            && v["hidden_act"] == "gelu_pytorch_tanh"
            && v["deepstack_visual_indexes"]
                .as_array()
                .is_none_or(Vec::is_empty),
        "unsupported Qwen3.5 vision configuration"
    );
    let positions = dimension(v, "num_position_embeddings")?;
    let config = Config {
        hidden: dimension(v, "hidden_size")?,
        intermediate: dimension(v, "intermediate_size")?,
        heads: dimension(v, "num_heads")?,
        depth: dimension(v, "depth")?,
        side: positions.isqrt(),
        out: dimension(v, "out_hidden_size")?,
    };
    ensure!(
        config.side * config.side == positions
            && config.hidden.is_multiple_of(config.heads)
            && (config.hidden / config.heads).is_multiple_of(4),
        "unsupported vision position/head geometry"
    );
    Ok(config)
}
pub(super) fn load(
    root: &Value,
    options: &ModelOptions,
    store: &TensorStore,
    domain: u32,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<Weights> {
    let config = config(root)?;
    let positions = config.side * config.side;
    ensure!(domain < 16, "no free IOMMU domain for vision weights");
    let (device, backend) = float_backend(options, domain)?;
    let h = config.hidden;
    let f = config.intermediate;
    let patch = projection(
        store,
        &backend,
        "model.visual.patch_embed.proj",
        &[h, 3, 2, 16, 16],
        Activation::None,
    )?;
    let pos = store.get("model.visual.pos_embed.weight")?;
    pos.require_shape(&[positions, h], "vision pos_embed")?;
    let position = pos.floats()?;
    let mut blocks = Vec::with_capacity(config.depth);
    for i in 0..config.depth {
        ensure!(
            !cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)),
            "generation cancelled"
        );
        let p = format!("model.visual.blocks.{i}");
        blocks.push(Block {
            norm1: norm(store, &format!("{p}.norm1"), h)?,
            norm2: norm(store, &format!("{p}.norm2"), h)?,
            qkv: linear(
                store,
                &backend,
                &format!("{p}.attn.qkv"),
                h,
                3 * h,
                Activation::None,
            )?,
            proj: linear(
                store,
                &backend,
                &format!("{p}.attn.proj"),
                h,
                h,
                Activation::None,
            )?,
            fc1: linear(
                store,
                &backend,
                &format!("{p}.mlp.linear_fc1"),
                h,
                f,
                Activation::GeluTanh,
            )?,
            fc2: linear(
                store,
                &backend,
                &format!("{p}.mlp.linear_fc2"),
                f,
                h,
                Activation::None,
            )?,
        });
    }
    let merger = Merger {
        norm: norm(store, "model.visual.merger.norm", h)?,
        fc1: linear(
            store,
            &backend,
            "model.visual.merger.linear_fc1",
            4 * h,
            4 * h,
            Activation::None,
        )?,
        fc2: linear(
            store,
            &backend,
            "model.visual.merger.linear_fc2",
            4 * h,
            config.out,
            Activation::None,
        )?,
    };
    Ok(Weights {
        config,
        patch,
        position,
        blocks,
        merger,
        backend: device,
    })
}

impl Weights {
    pub(super) fn encode<T: Element>(
        &self,
        image: &PreparedImage,
        ctx: &mut EncodeContext<'_>,
    ) -> Result<Vec<T>> {
        let (pool, cancel, trace, stages) = (ctx.pool, ctx.cancel, ctx.trace, &mut ctx.stages);
        let c = &self.config;
        let (grid, patches) = image.qwen35()?;
        let rows = grid[1] * grid[2];
        let h = c.hidden;
        let mut attention = self.backend.full_attention(c.heads, h / c.heads, rows)?;
        let mut hidden = vec![T::default(); rows * h];
        let mut normalized = hidden.clone();
        let mut qkv = vec![T::default(); rows * 3 * h];
        let mut q = hidden.clone();
        let mut k = hidden.clone();
        let mut v = hidden.clone();
        let mut attended = hidden.clone();
        let mut projected = hidden.clone();
        let mut ff = vec![T::default(); rows * c.intermediate];
        let positions = math::patch_positions(grid[1], grid[2]);
        stages.mark("allocation");
        let rotary = T::prepare_rotary(c.heads, h / c.heads, &positions)?;
        stages.mark("rope_prepare");
        T::linear(&self.patch, &T::input(patches), &mut hidden, rows)?;
        stages.mark("patch_linear");
        T::position(&mut hidden, &self.position, h, c.side, grid[1], grid[2])?;
        T::trace(trace, -1, "vision_patch_position", &hidden)?;
        stages.mark("position");
        for (index, block) in self.blocks.iter().enumerate() {
            ensure!(!cancel.load(Ordering::Relaxed), "generation cancelled");
            T::norm(&block.norm1, pool, &hidden, &mut normalized)?;
            stages.mark("norm1");
            T::linear(&block.qkv, &normalized, &mut qkv, rows)?;
            stages.mark("qkv_linear");
            for r in 0..rows {
                q[r * h..(r + 1) * h].copy_from_slice(&qkv[r * 3 * h..r * 3 * h + h]);
                k[r * h..(r + 1) * h].copy_from_slice(&qkv[r * 3 * h + h..r * 3 * h + 2 * h]);
                v[r * h..(r + 1) * h].copy_from_slice(&qkv[r * 3 * h + 2 * h..(r + 1) * 3 * h]);
            }
            T::rotary(&rotary, pool, &mut q)?;
            T::rotary(&rotary, pool, &mut k)?;
            stages.mark("qkv_split_rope");
            T::attention(&mut attention, &q, &k, &v, &mut attended, rows)?;
            stages.mark("attention");
            T::linear(&block.proj, &attended, &mut projected, rows)?;
            stages.mark("attention_output_linear");
            T::add(pool, &mut hidden, &projected)?;
            stages.mark("residual1");
            T::norm(&block.norm2, pool, &hidden, &mut normalized)?;
            stages.mark("norm2");
            T::linear(&block.fc1, &normalized, &mut ff, rows)?;
            stages.mark("mlp_up_gelu");
            T::linear(&block.fc2, &ff, &mut projected, rows)?;
            stages.mark("mlp_down_linear");
            T::add(pool, &mut hidden, &projected)?;
            T::trace(trace, index as i32, "vision_hidden", &hidden)?;
            stages.mark("residual2_trace");
        }
        drop(attention);
        ensure!(!cancel.load(Ordering::Relaxed), "generation cancelled");
        T::norm(&self.merger.norm, pool, &hidden, &mut normalized)?;
        stages.mark("merger_norm");
        let merged = rows / 4;
        let mut temp = vec![T::default(); rows * h];
        stages.mark("merger_allocation");
        T::linear(&self.merger.fc1, &normalized, &mut temp, merged)?;
        stages.mark("merger_fc1");
        T::merger_gelu(pool, &mut temp);
        stages.mark("merger_gelu");
        let mut features = vec![T::default(); merged * c.out];
        T::linear(&self.merger.fc2, &temp, &mut features, merged)?;
        stages.mark("merger_fc2");
        Ok(features)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tuning_shapes_use_config_and_merged_image_rows() -> anyhow::Result<()> {
        let mut config: serde_json::Value = serde_json::from_str(include_str!(
            "../../../llm_generated_docs/evidence/qwen35_mtp/official_config.json"
        ))?;
        // Make the test independent of the hard-coded C7 benchmark geometries.
        config["vision_config"]["hidden_size"] = 512.into();
        config["vision_config"]["intermediate_size"] = 2048.into();
        let shapes = tuning_shapes(&config, &[384])?;
        assert_eq!(shapes.len(), 7);
        assert_eq!(shapes[3].activation, Activation::GeluTanh);
        assert_eq!(shapes[5].activation, Activation::None);
        assert_eq!((shapes[0].rows, shapes[0].k, shapes[0].n), (384, 1536, 512));
        assert_eq!((shapes[4].k, shapes[4].n), (2048, 512));
        assert_eq!((shapes[5].rows, shapes[5].k, shapes[5].n), (96, 2048, 2048));
        assert!(tuning_shapes(&config, &[3]).is_err());
        let large = tuning_shapes(&config, &[4096])?;
        assert_eq!(large[0].rows, 4096);
        assert_eq!(large[5].rows, 1024);
        config["model_type"] = "qwen3_5_moe".into();
        config["vision_config"]["hidden_size"] = 1152.into();
        config["vision_config"]["num_heads"] = 16.into();
        let moe = tuning_shapes(&config, &[1024])?;
        assert_eq!((moe[1].k, moe[1].n), (1152, 3456));
        Ok(())
    }
}
