//! MiniCPM-V HD slicing and Canvas M-RoPE for image prompts.
use super::{
    CropPatches, DownsampleMode, ImageProcessor, MAX_IMAGES, PreparedImage, PreparedImageData,
};
use crate::input::{PreparedInput, VisualSpan};
use anyhow::{Context, Result, anyhow, ensure};
use image::RgbImage;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::Path;

const PATCH: usize = 14;

#[derive(Debug, Clone)]
pub(crate) struct Processor {
    max_slices: usize,
    resolution: usize,
    downsample: DownsampleMode,
    output_factor: usize,
    slice_start: u32,
    slice_end: u32,
    newline: u32,
    image_ids: Option<Vec<Vec<u32>>>,
}

impl Processor {
    pub(super) fn load(path: &Path, root: &Value, config: &Value) -> Result<Self> {
        ensure!(
            root["vision_config"]["patch_size"] == PATCH
                && root["mrope_mode"].as_str().unwrap_or("canvas") == "canvas",
            "unsupported MiniCPM-V vision patch geometry or RoPE mode"
        );
        let downsample = DownsampleMode::from_config(root)?;
        let image_ids = if config["use_image_id"].as_bool().unwrap_or(true) {
            let tc: Value =
                serde_json::from_slice(&std::fs::read(path.join("tokenizer_config.json"))?)?;
            let lookup = |key, default| {
                tc[key]
                    .as_str()
                    .or(tc["extra_special_tokens"][key].as_str())
                    .unwrap_or(default)
            };
            let start = lookup("image_id_start_token", "<image_id>");
            let end = lookup("image_id_end_token", "</image_id>");
            let tokenizer = tokenizers::Tokenizer::from_file(path.join("tokenizer.json"))
                .map_err(|e| anyhow!("load image ID tokenizer: {e}"))?;
            Some(
                (0..MAX_IMAGES)
                    .map(|i| {
                        tokenizer
                            .encode(format!("{start}{i}{end}"), false)
                            .map(|v| v.get_ids().to_vec())
                            .map_err(|e| anyhow!("encode image ID: {e}"))
                    })
                    .collect::<Result<_>>()?,
            )
        } else {
            None
        };
        let max_slices = config["max_slice_nums"].as_u64().unwrap_or(9) as usize;
        let resolution = config["scale_resolution"].as_u64().unwrap_or(448) as usize;
        ensure!(
            resolution > 0 && resolution <= 32768 && max_slices <= 9,
            "unsupported HD slicing budget"
        );
        let id = |key| super::processor::required_id(root, key);
        Ok(Self {
            max_slices: if config["slice_mode"].as_bool().unwrap_or(true) {
                max_slices
            } else {
                0
            },
            resolution,
            downsample,
            output_factor: downsample.output_factor(root)?,
            slice_start: id("slice_start_id")?,
            slice_end: id("slice_end_id")?,
            newline: id("newline_id")?,
            image_ids,
        })
    }

    pub(super) fn prepare(
        &self,
        image: RgbImage,
        mean: [f32; 3],
        std: [f32; 3],
    ) -> Result<PreparedImage> {
        let (w, h) = (image.width() as usize, image.height() as usize);
        ensure!(
            h > 0 && w > 0 && h.max(w) <= 200 * h.min(w),
            "invalid image aspect ratio (maximum 200)"
        );
        let grid = self.slice_grid(h, w);
        let [th, tw] = self.resize_shape(h as f64, w as f64, grid.is_none());
        let thumb = super::resize::bicubic(image.clone(), tw as u32, th as u32);
        let mut hash = Sha256::new();
        hash.update(b"minicpmv47-pil-bicubic-v1");
        hash.update([
            self.downsample.merge_factor() as u8,
            self.output_factor as u8,
        ]);
        for v in mean.iter().chain(&std) {
            hash.update(v.to_le_bytes());
        }
        let mut pack = |rgb: &RgbImage, [x0, y0]: [usize; 2], [h, w]: [usize; 2]| {
            let grid_hw = [h / PATCH, w / PATCH];
            for dim in grid_hw {
                hash.update((dim as u64).to_le_bytes());
            }
            for y in y0..y0 + h {
                let start = (y * rgb.width() as usize + x0) * 3;
                hash.update(&rgb.as_raw()[start..start + w * 3]);
            }
            let mut patches = Vec::with_capacity(h * w * 3);
            for py in 0..grid_hw[0] {
                for px in 0..grid_hw[1] {
                    for c in 0..3 {
                        for dy in 0..PATCH {
                            for dx in 0..PATCH {
                                let pixel = rgb.get_pixel(
                                    (x0 + px * PATCH + dx) as u32,
                                    (y0 + py * PATCH + dy) as u32,
                                )[c];
                                patches.push((pixel as f32 / 255.0 - mean[c]) / std[c]);
                            }
                        }
                    }
                }
            }
            CropPatches {
                grid_hw,
                patches: patches.into(),
            }
        };
        let mut crops = vec![pack(&thumb, [0, 0], [th, tw])];
        if let Some([r, c]) = grid {
            let [h, w] = self.resize_shape(
                aligned(h as f64, r) as f64 / r as f64,
                aligned(w as f64, c) as f64 / c as f64,
                true,
            );
            let refined = super::resize::bicubic(image, (w * c) as u32, (h * r) as u32);
            for y in 0..r {
                for x in 0..c {
                    crops.push(pack(&refined, [x * w, y * h], [h, w]));
                }
            }
        }
        Ok(PreparedImage {
            identity: hash.finalize().into(),
            data: PreparedImageData::MiniCpmV47 {
                crops,
                slice_grid: grid,
                downsample_mode: self.downsample,
                output_factor: self.output_factor,
            },
        })
    }

    fn slice_grid(&self, h: usize, w: usize) -> Option<[usize; 2]> {
        let multiple = (h * w)
            .div_ceil(self.resolution.pow(2))
            .min(self.max_slices);
        if multiple <= 1 {
            return None;
        }
        let log_ratio = (w as f64 / h as f64).ln();
        let mut best = [1, 1];
        let mut error = f64::INFINITY;
        for n in (multiple - 1).max(2)..=(multiple + 1).min(self.max_slices) {
            for r in (1..=n).filter(|&r| n.is_multiple_of(r)) {
                let c = n / r;
                let candidate = (log_ratio - (c as f64 / r as f64).ln()).abs();
                if candidate < error || (candidate == error && r > best[0]) {
                    best = [r, c];
                    error = candidate;
                }
            }
        }
        Some(best)
    }

    fn resize_shape(&self, mut h: f64, mut w: f64, upscale: bool) -> [usize; 2] {
        if upscale || h * w > self.resolution.pow(2) as f64 {
            let ratio = w / h;
            h = (self.resolution as f64 / ratio.sqrt()).trunc();
            w = (h * ratio).trunc();
        }
        let divisor = PATCH * self.output_factor;
        [aligned(h, divisor), aligned(w, divisor)]
    }

    pub(crate) fn expand_image(
        &self,
        input: &mut PreparedInput,
        ids: &ImageProcessor,
        local_id: usize,
        image_index: usize,
    ) -> Result<()> {
        let PreparedImageData::MiniCpmV47 {
            crops,
            slice_grid,
            downsample_mode,
            output_factor,
        } = &input.images[image_index].data
        else {
            anyhow::bail!("expected MiniCPM-V image patches");
        };
        ensure!(
            *downsample_mode == self.downsample && *output_factor == self.output_factor,
            "MiniCPM-V image downsampling mismatch"
        );
        if let Some(image_ids) = &self.image_ids {
            input.tokens.extend_from_slice(&image_ids[local_id]);
        }
        let mut feature_offset = 0;
        for (i, crop) in crops.iter().enumerate() {
            let (start, end) = if i == 0 {
                (ids.vision_start, ids.vision_end)
            } else {
                let [_, cols] = slice_grid.context("missing image slice grid")?;
                if i > 1 && (i - 1).is_multiple_of(cols) {
                    input.tokens.push(self.newline);
                }
                (self.slice_start, self.slice_end)
            };
            let tokens = crop.grid_hw.iter().product::<usize>() / self.output_factor.pow(2);
            input.tokens.push(start);
            input.image_spans.push(VisualSpan {
                start: input.tokens.len(),
                image_index,
                feature_offset,
                tokens,
            });
            input
                .tokens
                .extend(std::iter::repeat_n(ids.image_token, tokens));
            input.tokens.push(end);
            feature_offset += tokens;
        }
        Ok(())
    }

    pub(crate) fn canvas_positions(&self, input: &mut PreparedInput, ids: &ImageProcessor) {
        let markers = [
            ids.vision_start,
            ids.vision_end,
            self.slice_start,
            self.slice_end,
            self.newline,
        ];
        let mut positions = vec![[0; 3]; input.tokens.len()];
        let mut cursor = 0;
        let mut origin = 0;
        let mut spans = input.image_spans.as_slice();
        while let Some(thumb) = spans.first() {
            let PreparedImageData::MiniCpmV47 {
                crops, slice_grid, ..
            } = &input.images[thumb.image_index].data
            else {
                unreachable!()
            };
            let (frame, remaining) = spans.split_at(crops.len());
            spans = remaining;
            let start = thumb.start - 1;
            text_positions(&mut positions[cursor..start], origin);
            let gap = start - cursor;
            // Marker-only gaps join two frames in the same visual group.
            origin += gap
                + usize::from(
                    cursor > 0
                        && gap > 0
                        && input.tokens[cursor..start]
                            .iter()
                            .all(|t| markers.contains(t)),
                );
            let last = frame.last().unwrap().end();
            let end = last
                + input.tokens[last..]
                    .iter()
                    .take_while(|t| markers.contains(t))
                    .count();
            positions[start..end].fill([origin; 3]);
            positions[start] = [origin, origin.saturating_sub(1), origin.saturating_sub(1)];

            let [th, tw] = crops[0].grid_hw.map(|n| n / self.output_factor);
            let [r, c] = slice_grid.unwrap_or([1, 1]);
            let [sh, sw] = crops
                .get(1)
                .unwrap_or(&crops[0])
                .grid_hw
                .map(|n| n / self.output_factor);
            let [ch, cw] = [r * sh, c * sw];
            positions[thumb.end()] = [origin, origin + ch, origin + cw];
            let h_coords = canvas_axis(th, ch);
            let w_coords = canvas_axis(tw, cw);
            for (row, &y) in positions[thumb.start..thumb.end()]
                .chunks_exact_mut(tw)
                .zip(&h_coords)
            {
                for (pos, &x) in row.iter_mut().zip(&w_coords) {
                    *pos = [origin, origin + y, origin + x];
                }
            }
            for (k, slice) in frame[1..].iter().enumerate() {
                let (y, x) = (origin + k / c * sh, origin + k % c * sw);
                positions[slice.start - 1] = [origin, y, x];
                positions[slice.end()] = [origin, y + sh - 1, x + sw - 1];
                for (i, pos) in positions[slice.start..slice.end()].iter_mut().enumerate() {
                    *pos = [origin, y + i / sw, x + i % sw];
                }
                if k % c == c - 1 && k + 1 < frame.len() - 1 {
                    positions[slice.end() + 1] = [origin, y + sh - 1, origin + cw];
                }
            }
            origin += ch.max(cw) + 1;
            // The upstream marker scan can extend through the next frame's
            // opening marker. That frame overwrites its own marker.
            cursor = spans.first().map_or(end, |next| end.min(next.start - 1));
        }
        text_positions(&mut positions[cursor..], origin);
        input.next_position = positions.iter().flatten().max().map_or(0, |p| p + 1);
        input.positions = positions;
    }
}

fn aligned(n: f64, divisor: usize) -> usize {
    ((n / divisor as f64).round_ties_even() as usize).max(1) * divisor
}

fn text_positions(positions: &mut [[usize; 3]], base: usize) {
    for (i, p) in positions.iter_mut().enumerate() {
        *p = [base + i; 3];
    }
}

fn canvas_axis(len: usize, canvas: usize) -> Vec<usize> {
    let end = (canvas - 1) as f32;
    let step = end / len.saturating_sub(1).max(1) as f32;
    (0..len)
        .map(|i| {
            // torch.linspace computes the second half backwards from the endpoint.
            let x = if i < len / 2 || len == 1 {
                i as f32 * step
            } else {
                end - (len - 1 - i) as f32 * step
            };
            x.round_ties_even() as usize
        })
        .collect()
}
