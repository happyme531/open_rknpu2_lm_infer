//! Shared image input contract and decoding, independent of model selection.
use anyhow::{Result, ensure};
use std::sync::Arc;
pub mod math;
#[cfg(feature = "model-minicpmv47")]
mod minicpmv47;
mod processor;
mod prompt;
mod qwen35;
mod resize;
pub use processor::data_url;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum VisionFamily {
    Qwen35,
    #[cfg(feature = "model-minicpmv47")]
    MiniCpmV47,
}
impl VisionFamily {
    pub(crate) fn from_config(root: &serde_json::Value) -> Option<Self> {
        if !root["vision_config"].is_object() {
            return None;
        }
        Self::from_wrapper(root["model_type"].as_str()?)
    }

    pub(crate) fn from_wrapper(kind: &str) -> Option<Self> {
        match kind {
            "qwen3_5" | "qwen3_5_moe" => Some(Self::Qwen35),
            #[cfg(feature = "model-minicpmv47")]
            "minicpmv4_7" => Some(Self::MiniCpmV47),
            _ => None,
        }
    }
}

/// Per-image resize policy. The shared processor configuration stays unchanged.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImageDetail {
    Low,
    Auto,
    High,
}

pub const MAX_IMAGES: usize = 8;
pub const MAX_IMAGE_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_REQUEST_IMAGE_BYTES: usize = 16 * 1024 * 1024;

#[cfg(feature = "model-minicpmv47")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownsampleMode {
    X16,
    X4,
}

#[cfg(feature = "model-minicpmv47")]
impl DownsampleMode {
    pub(crate) fn from_config(root: &serde_json::Value) -> Result<Self> {
        match root["downsample_mode"].as_str().unwrap_or("16x") {
            "16x" => Ok(Self::X16),
            "4x" => Ok(Self::X4),
            mode => anyhow::bail!("unsupported MiniCPM-V downsampling {mode}"),
        }
    }

    pub(crate) fn output_factor(self, root: &serde_json::Value) -> Result<usize> {
        let rounds = root["merger_times"].as_u64().unwrap_or(1);
        ensure!(
            (1..=5).contains(&rounds),
            "unsupported MiniCPM-V merger count"
        );
        Ok(self.merge_factor() << (rounds - 1))
    }

    pub fn merge_factor(self) -> usize {
        match self {
            Self::X16 => 4,
            Self::X4 => 2,
        }
    }
}

#[cfg(feature = "model-minicpmv47")]
#[derive(Debug, Clone)]
pub struct CropPatches {
    pub grid_hw: [usize; 2],
    pub patches: Arc<[f32]>,
}

#[derive(Debug, Clone)]
pub enum PreparedImageData {
    Qwen35 {
        grid: [usize; 3],
        patches: Arc<[f32]>,
    },
    #[cfg(feature = "model-minicpmv47")]
    MiniCpmV47 {
        crops: Vec<CropPatches>,
        slice_grid: Option<[usize; 2]>,
        downsample_mode: DownsampleMode,
        output_factor: usize,
    },
}

#[derive(Debug, Clone)]
pub struct PreparedImage {
    pub identity: [u8; 32],
    pub data: PreparedImageData,
}

impl PreparedImage {
    pub fn validate(&self) -> Result<()> {
        let check = |[h, w]: [usize; 2], factor, width, patches: &[f32]| -> Result<()> {
            ensure!(
                h >= factor
                    && w >= factor
                    && h.is_multiple_of(factor)
                    && w.is_multiple_of(factor)
                    && h.checked_mul(w).and_then(|n| n.checked_mul(width)) == Some(patches.len()),
                "invalid prepared image geometry"
            );
            ensure!(
                patches.iter().all(|x| x.is_finite()),
                "nonfinite image patches"
            );
            Ok(())
        };
        match &self.data {
            PreparedImageData::Qwen35 {
                grid: [t, h, w],
                patches,
            } => {
                ensure!(*t == 1, "invalid image frame count");
                check([*h, *w], 2, 1536, patches)?;
            }
            #[cfg(feature = "model-minicpmv47")]
            PreparedImageData::MiniCpmV47 {
                crops,
                slice_grid,
                downsample_mode,
                output_factor,
            } => {
                let slices = if let Some([r, c]) = *slice_grid {
                    ensure!(r > 0 && c > 0, "empty image slice grid");
                    r.checked_mul(c)
                } else {
                    Some(0)
                };
                ensure!(
                    slices.and_then(|n| n.checked_add(1)) == Some(crops.len()),
                    "image slice count mismatch"
                );
                ensure!(
                    *output_factor >= downsample_mode.merge_factor()
                        && output_factor.is_power_of_two(),
                    "invalid image output merge factor"
                );
                for crop in crops {
                    check(crop.grid_hw, *output_factor, 588, &crop.patches)?;
                }
                ensure!(
                    crops[1..].windows(2).all(|c| c[0].grid_hw == c[1].grid_hw),
                    "image slices have different geometry"
                );
            }
        }
        Ok(())
    }

    pub fn tokens(&self) -> usize {
        match &self.data {
            PreparedImageData::Qwen35 {
                grid: [_, h, w], ..
            } => h * w / 4,
            #[cfg(feature = "model-minicpmv47")]
            PreparedImageData::MiniCpmV47 { output_factor, .. } => {
                self.patch_rows() / output_factor.pow(2)
            }
        }
    }

    pub fn patch_rows(&self) -> usize {
        match &self.data {
            PreparedImageData::Qwen35 {
                grid: [_, h, w], ..
            } => h * w,
            #[cfg(feature = "model-minicpmv47")]
            PreparedImageData::MiniCpmV47 { crops, .. } => {
                crops.iter().map(|c| c.grid_hw[0] * c.grid_hw[1]).sum()
            }
        }
    }

    /// Patch grids in encoding order, thumbnail first for sliced images.
    pub fn grids(&self) -> Vec<[usize; 2]> {
        match &self.data {
            PreparedImageData::Qwen35 {
                grid: [_, h, w], ..
            } => vec![[*h, *w]],
            #[cfg(feature = "model-minicpmv47")]
            PreparedImageData::MiniCpmV47 { crops, .. } => {
                crops.iter().map(|c| c.grid_hw).collect()
            }
        }
    }

    pub fn pixel_size(&self) -> [usize; 2] {
        match &self.data {
            PreparedImageData::Qwen35 {
                grid: [_, h, w], ..
            } => [w * 16, h * 16],
            #[cfg(feature = "model-minicpmv47")]
            PreparedImageData::MiniCpmV47 { crops, .. } => {
                let [h, w] = crops[0].grid_hw;
                [w * 14, h * 14]
            }
        }
    }

    pub fn qwen35(&self) -> Result<([usize; 3], &[f32])> {
        match &self.data {
            PreparedImageData::Qwen35 { grid, patches } => Ok((*grid, patches)),
            #[cfg(feature = "model-minicpmv47")]
            PreparedImageData::MiniCpmV47 { .. } => anyhow::bail!("expected Qwen3.5 image patches"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ImageProcessor {
    pub image_token: u32,
    pub vision_start: u32,
    pub vision_end: u32,
    pub video_token: u32,
    layout: VisionLayout,
    mean: [f32; 3],
    std: [f32; 3],
}

#[derive(Debug, Clone)]
enum VisionLayout {
    Qwen35(qwen35::Processor),
    #[cfg(feature = "model-minicpmv47")]
    MiniCpmV47(minicpmv47::Processor),
}

pub(crate) fn processor_limit() -> usize {
    MAX_REQUEST_IMAGE_BYTES
}
