//! NaViT SigLIP tower for MiniCPM-V 4.7.
use super::{Block, Merger, encoder::EncodeContext, load, storage::Element};
use crate::{
    layers::layer_norm::LayerNorm,
    model::{ModelOptions, checkpoint::TensorStore},
    npu::{Activation, Backend, FloatBackend, FloatLinear, FullAttention},
    vision::{DownsampleMode, PreparedImage, PreparedImageData},
};
use anyhow::{Result, ensure};
use rayon::{ThreadPool, prelude::*};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};

const PATCH_WIDTH: usize = 3 * 14 * 14;

struct Config {
    hidden: usize,
    intermediate: usize,
    heads: usize,
    depth: usize,
    side: usize,
    output: usize,
    insert_layer: usize,
    mergers: usize,
    mode: DownsampleMode,
    output_factor: usize,
}

impl Config {
    fn parse(root: &Value) -> Result<Self> {
        let v = &root["vision_config"];
        let image_size = load::dimension(v, "image_size")?;
        let hidden = load::dimension(v, "hidden_size")?;
        let heads = load::dimension(v, "num_attention_heads")?;
        let depth = load::dimension(v, "num_hidden_layers")?;
        let insert_layer = root["insert_layer_id"].as_u64().unwrap_or(6) as usize;
        let mode = DownsampleMode::from_config(root)?;
        let output_factor = mode.output_factor(root)?;
        let mergers = root["merger_times"].as_u64().unwrap_or(1) as usize;
        let two_by_two = |v: &Value| {
            v.is_null()
                || v.as_array()
                    .is_some_and(|a| a.len() == 2 && a.iter().all(|n| *n == 2))
        };
        ensure!(
            v["patch_size"] == 14
                && v["num_channels"] == 3
                && v["hidden_act"] == "gelu_pytorch_tanh"
                && image_size.is_multiple_of(14)
                && hidden.is_multiple_of(heads)
                && insert_layer < depth
                && mergers > 0
                && two_by_two(&v["window_kernel_size"])
                && two_by_two(&root["merge_kernel_size"])
                && v["layer_norm_eps"].as_f64().unwrap_or(1e-6) == 1e-6,
            "unsupported MiniCPM-V vision tower configuration"
        );
        Ok(Self {
            hidden,
            heads,
            depth,
            insert_layer,
            mergers,
            side: image_size / 14,
            intermediate: load::dimension(v, "intermediate_size")?,
            output: load::dimension(&root["text_config"], "hidden_size")?,
            mode,
            output_factor,
        })
    }
}

pub(super) fn tuning_shapes(
    root: &Value,
    rows: &[usize],
) -> Result<Vec<crate::model::LinearShape>> {
    use crate::model::LinearShape;
    let c = Config::parse(root)?;
    let mut shapes = Vec::new();
    let h = c.hidden;
    let f = c.intermediate;
    let mut add = |name, rows, k, n, activation| {
        shapes.push(LinearShape {
            name,
            rows,
            k,
            n,
            activation,
        })
    };
    for &m in rows {
        let divisor = c.output_factor.pow(2);
        ensure!(
            m > 0 && m.is_multiple_of(divisor),
            "MiniCPM-V patch rows must be a positive multiple of {divisor}"
        );
        add("patch", m, PATCH_WIDTH, h, Activation::None);
        let mut block = |rows| {
            add("qkv", rows, h, 3 * h, Activation::None);
            add("attention_output", rows, h, h, Activation::None);
            add("mlp_up", rows, h, f, Activation::GeluTanh);
            add("mlp_down", rows, f, h, Activation::None);
        };
        block(m);
        let mut rows = m;
        if c.mode == DownsampleMode::X16 {
            rows /= 4;
            if c.insert_layer + 1 < c.depth {
                block(rows);
            }
            add("vit_merger_up", rows, 4 * h, 4 * f, Activation::GeluTanh);
            add("vit_merger_down", rows, 4 * f, h, Activation::None);
        }
        for i in 0..c.mergers {
            rows /= 4;
            let out = if i + 1 == c.mergers { c.output } else { h };
            add("merger_fc1", rows, 4 * h, 4 * h, Activation::None);
            add("merger_fc2", rows, 4 * h, out, Activation::None);
        }
    }
    Ok(shapes)
}

struct WindowMerger {
    norm: LayerNorm,
    qkv: FloatLinear,
    proj: FloatLinear,
    mlp: Merger,
}

pub(super) struct Weights {
    config: Config,
    pub(super) backend: Backend,
    patch: FloatLinear,
    position: Vec<f32>,
    blocks: Vec<Block>,
    window: Option<WindowMerger>,
    post: LayerNorm,
    mergers: Vec<Merger>,
}

fn qkv(store: &TensorStore, backend: &FloatBackend, prefix: &str, h: usize) -> Result<FloatLinear> {
    let mut weights = Vec::with_capacity(3 * h * h);
    let mut biases = Vec::with_capacity(3 * h);
    for kind in ["q", "k", "v"] {
        let name = format!("{prefix}.{kind}_proj");
        let weight = store.get(&format!("{name}.weight"))?;
        let bias = store.get(&format!("{name}.bias"))?;
        weight.require_shape(&[h, h], &name)?;
        bias.require_shape(&[h], &name)?;
        weights.extend(weight.floats()?);
        biases.extend(bias.floats()?);
    }
    backend.load(&weights, &biases, h, 3 * h)
}

fn cancelled(cancel: Option<&AtomicBool>) -> Result<()> {
    ensure!(
        !cancel.is_some_and(|c| c.load(Ordering::Relaxed)),
        "generation cancelled"
    );
    Ok(())
}

impl Weights {
    pub(super) fn load(
        root: &Value,
        options: &ModelOptions,
        store: &TensorStore,
        domain: u32,
        cancel: Option<&AtomicBool>,
    ) -> Result<Self> {
        let config = Config::parse(root)?;
        cancelled(cancel)?;
        let (backend, floats) = load::float_backend(options, domain)?;
        let (h, f) = (config.hidden, config.intermediate);
        let prefix = "model.vision_tower";
        let patch = load::projection(
            store,
            &floats,
            &format!("{prefix}.embeddings.patch_embedding"),
            &[h, 3, 14, 14],
            Activation::None,
        )?;
        let position = store.get(&format!("{prefix}.embeddings.position_embedding.weight"))?;
        position.require_shape(&[config.side.pow(2), h], "MiniCPM-V position embedding")?;
        let position = position.floats()?;
        let norm = |p: &str, width| load::norm(store, p, width);
        let linear = |p: &str, k, n, activation| load::linear(store, &floats, p, k, n, activation);
        let mut blocks = Vec::with_capacity(config.depth);
        for i in 0..config.depth {
            cancelled(cancel)?;
            let p = format!("{prefix}.encoder.layers.{i}");
            blocks.push(Block {
                norm1: norm(&format!("{p}.layer_norm1"), h)?,
                norm2: norm(&format!("{p}.layer_norm2"), h)?,
                qkv: qkv(store, &floats, &format!("{p}.self_attn"), h)?,
                proj: linear(&format!("{p}.self_attn.out_proj"), h, h, Activation::None)?,
                fc1: linear(&format!("{p}.mlp.fc1"), h, f, Activation::GeluTanh)?,
                fc2: linear(&format!("{p}.mlp.fc2"), f, h, Activation::None)?,
            });
        }
        let merger = |p: &str, w, out, activation| -> Result<Merger> {
            Ok(Merger {
                norm: norm(&format!("{p}.pre_norm"), 4 * h)?,
                fc1: linear(&format!("{p}.linear_1"), 4 * h, w, activation)?,
                fc2: linear(&format!("{p}.linear_2"), w, out, Activation::None)?,
            })
        };
        cancelled(cancel)?;
        let window = if config.mode == DownsampleMode::X16 {
            let p = format!("{prefix}.vit_merger");
            Some(WindowMerger {
                norm: norm(&format!("{p}.layer_norm1"), h)?,
                qkv: qkv(store, &floats, &format!("{p}.self_attn"), h)?,
                proj: linear(&format!("{p}.self_attn.out_proj"), h, h, Activation::None)?,
                mlp: merger(&p, 4 * f, h, Activation::GeluTanh)?,
            })
        } else {
            None
        };
        let post = norm(&format!("{prefix}.post_layernorm"), h)?;
        let mut mergers = Vec::with_capacity(config.mergers);
        for i in 0..config.mergers {
            cancelled(cancel)?;
            let out = if i + 1 == config.mergers {
                config.output
            } else {
                h
            };
            mergers.push(merger(
                &format!("model.merger.mlp.{i}"),
                4 * h,
                out,
                Activation::None,
            )?);
        }
        Ok(Self {
            config,
            backend,
            patch,
            position,
            blocks,
            window,
            post,
            mergers,
        })
    }

    pub(super) fn encode<T: Element>(
        &self,
        image: &PreparedImage,
        ctx: &mut EncodeContext<'_>,
    ) -> Result<Vec<T>> {
        let (pool, cancel, trace) = (ctx.pool, ctx.cancel, ctx.trace);
        let PreparedImageData::MiniCpmV47 {
            crops,
            downsample_mode,
            output_factor,
            ..
        } = &image.data
        else {
            anyhow::bail!("expected MiniCPM-V image patches");
        };
        let c = &self.config;
        ensure!(
            *downsample_mode == c.mode && *output_factor == c.output_factor,
            "MiniCPM-V image downsampling mismatch"
        );
        let factor = c.output_factor;
        ensure!(
            crops
                .iter()
                .all(|c| c.grid_hw.iter().all(|d| d.is_multiple_of(factor))),
            "patch grid is not divisible by all merger stages"
        );
        let h = c.hidden;
        let mut shapes: Vec<_> = crops.iter().map(|c| c.grid_hw).collect();
        let mut rows = image.patch_rows();
        let mut hidden = vec![T::default(); rows * h];
        let patches: Vec<_> = crops
            .iter()
            .flat_map(|c| c.patches.iter().copied())
            .collect();
        T::linear(&self.patch, &T::input(&patches), &mut hidden, rows)?;
        drop(patches);
        ctx.stages.mark("patch_linear");
        let pos = position_ids(&shapes, c.side);
        let table = &self.position;
        pool.install(|| {
            hidden
                .par_chunks_exact_mut(h)
                .zip(pos)
                .for_each(|(row, index)| {
                    for (x, &p) in row.iter_mut().zip(&table[index * h..][..h]) {
                        *x = T::from_f32(x.to_f32() + p);
                    }
                });
        });
        T::trace(trace, -1, "vision_patch_position", &hidden)?;
        ctx.stages.mark("position");
        let max_crop = shapes.iter().map(|[h, w]| h * w).max().unwrap();
        let mut attention = self
            .backend
            .full_attention(c.heads, h / c.heads, max_crop)?;
        let mut work = Scratch::<T>::new(rows, h, c.intermediate, max_crop);
        ctx.stages.mark("allocation");
        for (index, block) in self.blocks.iter().enumerate() {
            cancelled(Some(cancel))?;
            work.block(block, &mut hidden, &shapes, &mut attention, ctx)?;
            T::trace(trace, index as i32, "vision_hidden", &hidden)?;
            ctx.stages.mark("residual2_trace");
            if let Some(window) = &self.window
                && index == c.insert_layer
            {
                hidden = work.merge_windows(window, &hidden, &shapes, c.heads, pool)?;
                for [height, width] in &mut shapes {
                    *height /= 2;
                    *width /= 2;
                }
                rows /= 4;
                T::trace(trace, index as i32, "vision_vit_merger", &hidden)?;
                ctx.stages.mark("vit_merger");
            }
        }
        drop(attention);
        T::norm(&self.post, pool, &hidden, &mut work.normalized[..rows * h])?;
        std::mem::swap(&mut hidden, &mut work.normalized);
        hidden.truncate(rows * h);
        T::trace(trace, -1, "vision_post_layernorm", &hidden)?;
        drop(work);
        ctx.stages.mark("post_layernorm");
        for (i, merger) in self.mergers.iter().enumerate() {
            cancelled(Some(cancel))?;
            let out = if i + 1 == self.mergers.len() {
                c.output
            } else {
                h
            };
            let flat = reorder_windows(&hidden, &shapes, h);
            rows /= 4;
            let width = 4 * h;
            let mut normalized = vec![T::default(); rows * width];
            T::norm(&merger.norm, pool, &flat, &mut normalized)?;
            let mut temp = flat;
            T::linear(&merger.fc1, &normalized, &mut temp, rows)?;
            T::merger_gelu(pool, &mut temp);
            hidden.resize(rows * out, T::default());
            T::linear(&merger.fc2, &temp, &mut hidden, rows)?;
            ctx.stages.mark("merger");
            for [height, width] in &mut shapes {
                *height /= 2;
                *width /= 2;
            }
        }
        Ok(hidden)
    }
}

struct Scratch<T> {
    width: usize,
    intermediate: usize,
    normalized: Vec<T>,
    qkv: Vec<T>,
    q: Vec<T>,
    k: Vec<T>,
    v: Vec<T>,
    attended: Vec<T>,
    projected: Vec<T>,
    ff: Vec<T>,
}

impl<T: Element> Scratch<T> {
    fn new(rows: usize, width: usize, intermediate: usize, crop_rows: usize) -> Self {
        let zeros = |n| vec![T::default(); n];
        Self {
            width,
            intermediate,
            normalized: zeros(rows * width),
            qkv: zeros(rows * 3 * width),
            q: zeros(crop_rows * width),
            k: zeros(crop_rows * width),
            v: zeros(crop_rows * width),
            attended: zeros(rows * width),
            projected: zeros(rows * width),
            ff: zeros(rows * intermediate),
        }
    }

    fn block(
        &mut self,
        b: &Block,
        hidden: &mut [T],
        crops: &[[usize; 2]],
        attention: &mut FullAttention,
        ctx: &mut EncodeContext<'_>,
    ) -> Result<()> {
        let pool = ctx.pool;
        let h = self.width;
        let rows = hidden.len() / h;
        let normalized = &mut self.normalized[..rows * h];
        let projected = &mut self.projected[..rows * h];
        let qkv = &mut self.qkv[..rows * 3 * h];
        let ff = &mut self.ff[..rows * self.intermediate];
        T::norm(&b.norm1, pool, hidden, normalized)?;
        ctx.stages.mark("norm1");
        T::linear(&b.qkv, normalized, qkv, rows)?;
        ctx.stages.mark("qkv_linear");
        let mut offset = 0;
        for &[height, width] in crops {
            cancelled(Some(ctx.cancel))?;
            let n = height * width;
            let size = n * h;
            for (i, row) in qkv[3 * offset..3 * (offset + size)]
                .chunks_exact(3 * h)
                .enumerate()
            {
                let r = i * h..(i + 1) * h;
                self.q[r.clone()].copy_from_slice(&row[..h]);
                self.k[r.clone()].copy_from_slice(&row[h..2 * h]);
                self.v[r].copy_from_slice(&row[2 * h..]);
            }
            ctx.stages.mark("qkv_split");
            T::attention(
                attention,
                &self.q[..size],
                &self.k[..size],
                &self.v[..size],
                &mut self.attended[offset..offset + size],
                n,
            )?;
            ctx.stages.mark("attention");
            offset += size;
        }
        T::linear(&b.proj, &self.attended[..rows * h], projected, rows)?;
        ctx.stages.mark("attention_output_linear");
        T::add(pool, hidden, projected)?;
        ctx.stages.mark("residual1");
        T::norm(&b.norm2, pool, hidden, normalized)?;
        ctx.stages.mark("norm2");
        T::linear(&b.fc1, normalized, ff, rows)?;
        ctx.stages.mark("mlp_up_gelu");
        T::linear(&b.fc2, ff, projected, rows)?;
        ctx.stages.mark("mlp_down_linear");
        T::add(pool, hidden, projected)
    }

    fn merge_windows(
        &mut self,
        w: &WindowMerger,
        hidden: &[T],
        crops: &[[usize; 2]],
        heads: usize,
        pool: &ThreadPool,
    ) -> Result<Vec<T>> {
        let h = self.width;
        let rows = hidden.len() / h;
        let mut residual = reorder_windows(hidden, crops, h);
        let normalized = &mut self.normalized[..rows * h];
        let projected = &mut self.projected[..rows * h];
        let attended = &mut self.attended[..rows * h];
        let qkv = &mut self.qkv[..rows * 3 * h];
        // LayerNorm is row-local, so it commutes with the window permutation.
        T::norm(&w.norm, pool, &residual, normalized)?;
        T::linear(&w.qkv, normalized, qkv, rows)?;
        pool.install(|| {
            attended
                .par_chunks_exact_mut(4 * h)
                .zip(qkv.par_chunks_exact(12 * h))
                .for_each(|(out, qkv)| window_attention(out, qkv, heads));
        });
        T::linear(&w.proj, attended, projected, rows)?;
        T::add(pool, &mut residual, projected)?;
        let windows = rows / 4;
        let mut merged = vec![T::default(); windows * h];
        T::norm(&w.mlp.norm, pool, &residual, normalized)?;
        let ff = &mut self.ff[..rows * self.intermediate];
        T::linear(&w.mlp.fc1, normalized, ff, windows)?;
        T::linear(&w.mlp.fc2, ff, &mut merged, windows)?;
        pool.install(|| {
            merged
                .par_chunks_exact_mut(h)
                .zip(residual.par_chunks_exact(4 * h))
                .for_each(|(out, patches)| {
                    for (d, x) in out.iter_mut().enumerate() {
                        let mean = (0..4).map(|i| patches[i * h + d].to_f32()).sum::<f32>() * 0.25;
                        *x = T::from_f32(x.to_f32() + T::from_f32(mean).to_f32());
                    }
                });
        });
        Ok(merged)
    }
}

fn position_ids(shapes: &[[usize; 2]], side: usize) -> Vec<usize> {
    let step = 1.0 / side as f64;
    let boundaries: Vec<_> = (0..side - 1)
        .map(|k| (step + k as f64 * step) as f32)
        .collect();
    let buckets = |n| {
        (0..n)
            .map(|i| boundaries.partition_point(|&b| b <= i as f32 / n as f32))
            .collect::<Vec<_>>()
    };
    let mut positions = Vec::new();
    for &[h, w] in shapes {
        let xs = buckets(w);
        for y in buckets(h) {
            positions.extend(xs.iter().map(|x| y * side + x));
        }
    }
    positions
}

fn reorder_windows<T: Copy>(input: &[T], crops: &[[usize; 2]], h: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(input.len());
    let mut offset = 0;
    for &[height, width] in crops {
        for y in (0..height).step_by(2) {
            for x in (0..width).step_by(2) {
                let a = offset + (y * width + x) * h;
                let b = a + width * h;
                out.extend_from_slice(&input[a..a + 2 * h]);
                out.extend_from_slice(&input[b..b + 2 * h]);
            }
        }
        offset += height * width * h;
    }
    out
}

fn window_attention<T: Element>(out: &mut [T], qkv: &[T], heads: usize) {
    let width = out.len() / 4;
    let dim = width / heads;
    let scale = (dim as f32).sqrt().recip();
    for head in 0..heads {
        let base = head * dim;
        for row in 0..4 {
            let q = &qkv[3 * width * row + base..][..dim];
            let scores: [f32; 4] = std::array::from_fn(|k| {
                let key = &qkv[3 * width * k + width + base..][..dim];
                q.iter()
                    .zip(key)
                    .map(|(&q, &k)| q.to_f32() * k.to_f32())
                    .sum::<f32>()
                    * scale
            });
            let peak = scores.into_iter().fold(f32::NEG_INFINITY, f32::max);
            let p = scores.map(|s| (s - peak).exp());
            let sum = p.into_iter().sum::<f32>();
            let value = |k, d| qkv[3 * width * k + 2 * width + base + d];
            for (d, target) in out[row * width + base..][..dim].iter_mut().enumerate() {
                let weighted = (0..4).map(|k| p[k] * value(k, d).to_f32()).sum::<f32>();
                *target = T::from_f32(weighted / sum);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tuning_shapes_follow_the_window_merger() -> Result<()> {
        let mut root: Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/minicpmv47/config.json"
        ))?;
        let shapes = tuning_shapes(&root, &[1024, 3072])?;
        for shape in &shapes {
            let expected = match shape.name {
                "mlp_up" | "vit_merger_up" => Activation::GeluTanh,
                _ => Activation::None,
            };
            assert_eq!(shape.activation, expected);
        }
        let has = |m, k, n| shapes.iter().any(|s| (s.rows, s.k, s.n) == (m, k, n));
        for m in [1024, 3072] {
            assert!(has(m, 588, 1152));
            assert!(has(m, 1152, 3456));
            assert!(has(m / 4, 1152, 3456));
            assert!(has(m / 4, 4608, 17216));
            assert!(has(m / 4, 17216, 1152));
            assert!(has(m / 16, 4608, 2048));
        }
        root["downsample_mode"] = "4x".into();
        let shapes = tuning_shapes(&root, &[1024])?;
        assert!(!shapes.iter().any(|s| s.name.starts_with("vit_merger")));
        assert!(
            shapes
                .iter()
                .any(|s| (s.rows, s.k, s.n) == (256, 4608, 2048))
        );
        Ok(())
    }

    #[test]
    fn position_ids_use_right_insertion_in_the_learned_grid() {
        assert_eq!(
            position_ids(&[[2, 4], [2, 2]], 70),
            [0, 17, 35, 52, 2450, 2467, 2485, 2502, 0, 35, 2450, 2485]
        );
    }
}
