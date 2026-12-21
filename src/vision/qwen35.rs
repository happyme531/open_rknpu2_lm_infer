//! Qwen3.5 spatial patches and image-token positions.
use super::{ImageDetail, ImageProcessor, PreparedImage, PreparedImageData};
use crate::input::{PreparedInput, VisualSpan};
use anyhow::{Context, Result, ensure};
use image::RgbImage;
use serde_json::Value;
use sha2::{Digest, Sha256};

#[derive(Debug, Clone)]
pub(super) struct Processor {
    min_pixels: usize,
    max_pixels: usize,
}

impl Processor {
    pub(super) fn load(p: &Value) -> Result<Self> {
        ensure!(
            p["patch_size"] == 16 && p["merge_size"] == 2 && p["temporal_patch_size"] == 2,
            "unsupported vision processor patch geometry"
        );
        let max_pixels = p["size"]["longest_edge"]
            .as_u64()
            .context("missing image max pixels")? as usize;
        let min_pixels = p["size"]["shortest_edge"]
            .as_u64()
            .context("missing image min pixels")? as usize;
        ensure!(
            min_pixels > 0 && min_pixels <= max_pixels,
            "invalid image pixel budget"
        );
        Ok(Self {
            min_pixels,
            max_pixels,
        })
    }

    pub(super) fn prepare(
        &self,
        decoded: RgbImage,
        mean: [f32; 3],
        std: [f32; 3],
        detail: ImageDetail,
    ) -> Result<PreparedImage> {
        let (sw, sh) = decoded.dimensions();
        // 每个视觉 token 对应 32×32 像素。low 复用原等比缩放，限制为约 256 个 token。
        let max = match detail {
            ImageDetail::Low => (512 * 512).clamp(self.min_pixels, self.max_pixels),
            _ => self.max_pixels,
        };
        let (height, width) = smart_resize(sh as usize, sw as usize, self.min_pixels, max, detail)?;
        let rgb = super::resize::bicubic(decoded, width as u32, height as u32);
        let (gh, gw) = (height / 16, width / 16);
        let mut patches = Vec::with_capacity(gh * gw * 1536);
        for bh in 0..gh / 2 {
            for bw in 0..gw / 2 {
                for ih in 0..2 {
                    for iw in 0..2 {
                        for c in 0..3 {
                            for _ in 0..2 {
                                for y in 0..16 {
                                    for x in 0..16 {
                                        let pixel = rgb.get_pixel(
                                            (bw * 32 + iw * 16 + x) as u32,
                                            (bh * 32 + ih * 16 + y) as u32,
                                        )[c];
                                        patches.push(
                                            (pixel as f32 * (1.0 / 255.0) - mean[c]) / std[c],
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut hash = Sha256::new();
        hash.update(b"qwen35-pil-bicubic-v1");
        hash.update((height as u64).to_le_bytes());
        hash.update((width as u64).to_le_bytes());
        for v in mean.iter().chain(&std) {
            hash.update(v.to_le_bytes());
        }
        hash.update(rgb.as_raw());
        Ok(PreparedImage {
            identity: hash.finalize().into(),
            data: PreparedImageData::Qwen35 {
                grid: [1, gh, gw],
                patches: patches.into(),
            },
        })
    }
}

pub(super) fn expand_image(
    result: &mut PreparedInput,
    ids: &ImageProcessor,
    tokens: &[u32],
    i: usize,
    image_index: usize,
    pos: usize,
) -> Result<usize> {
    ensure!(
        i > 0 && tokens[i - 1] == ids.vision_start && tokens.get(i + 1) == Some(&ids.vision_end),
        "invalid image placeholder; use image content parts"
    );
    let ([_, h, w], _) = result.images[image_index].qwen35()?;
    let (h, w) = (h / 2, w / 2);
    result.image_spans.push(VisualSpan {
        start: result.tokens.len(),
        image_index,
        feature_offset: 0,
        tokens: h * w,
    });
    for y in 0..h {
        for x in 0..w {
            result.tokens.push(ids.image_token);
            result.positions.push([pos, pos + y, pos + x]);
        }
    }
    Ok(pos + h.max(w))
}

fn smart_resize(
    h: usize,
    w: usize,
    min: usize,
    max: usize,
    detail: ImageDetail,
) -> Result<(usize, usize)> {
    ensure!(
        h > 0 && w > 0 && h.max(w) as f64 / h.min(w) as f64 <= 200.0,
        "invalid image aspect ratio (maximum 200)"
    );
    // high 优先向上对齐，避免细字因向下取整而丢失。超出模型预算时沿用原缩放策略。
    if detail == ImageDetail::High && h * w >= min {
        let (rh, rw) = (h.next_multiple_of(32), w.next_multiple_of(32));
        if rh * rw <= max {
            return Ok((rh, rw));
        }
    }
    let f = 32.0;
    let (mut rh, mut rw) = (
        (h as f64 / f).round_ties_even() as usize * 32,
        (w as f64 / f).round_ties_even() as usize * 32,
    );
    if rh * rw > max {
        let beta = ((h * w) as f64 / max as f64).sqrt();
        rh = ((h as f64 / beta / f).floor() as usize * 32).max(32);
        rw = ((w as f64 / beta / f).floor() as usize * 32).max(32);
    } else if rh * rw < min {
        let beta = (min as f64 / (h * w) as f64).sqrt();
        rh = (h as f64 * beta / f).ceil() as usize * 32;
        rw = (w as f64 * beta / f).ceil() as usize * 32;
    }
    Ok((rh, rw))
}
