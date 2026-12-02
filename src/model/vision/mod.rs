//! Lazy vision towers shared by the multimodal language runtimes.
mod encoder;
mod load;
#[cfg(feature = "model-minicpmv47")]
mod minicpmv47;
mod qwen35;
mod storage;
use crate::vision::VisionFamily;
use crate::{layers::layer_norm::LayerNorm, npu::FloatLinear};
use anyhow::Result;
pub use encoder::Encoder;
use serde_json::Value;

struct Block {
    norm1: LayerNorm,
    norm2: LayerNorm,
    qkv: FloatLinear,
    proj: FloatLinear,
    fc1: FloatLinear,
    fc2: FloatLinear,
}
struct Merger {
    norm: LayerNorm,
    fc1: FloatLinear,
    fc2: FloatLinear,
}

impl VisionFamily {
    pub(crate) fn tuning_shapes(
        self,
        root: &Value,
        rows: &[usize],
    ) -> Result<Vec<crate::model::LinearShape>> {
        match self {
            Self::Qwen35 => qwen35::tuning_shapes(root, rows),
            #[cfg(feature = "model-minicpmv47")]
            Self::MiniCpmV47 => minicpmv47::tuning_shapes(root, rows),
        }
    }

    pub(crate) fn patch_weight(self) -> &'static str {
        match self {
            Self::Qwen35 => "model.visual.patch_embed.proj.weight",
            #[cfg(feature = "model-minicpmv47")]
            Self::MiniCpmV47 => "model.vision_tower.embeddings.patch_embedding.weight",
        }
    }
}
