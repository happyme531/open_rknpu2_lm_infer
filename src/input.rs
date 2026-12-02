//! Prepared multimodal input. KV rows, RoPE coordinates and image identities
//! are distinct; NPU batch padding is never represented here.
use crate::vision::{ImageProcessor, MAX_IMAGES, PreparedImage, ProcessorLayout};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct VisualSpan {
    pub start: usize,
    pub image_index: usize,
    pub feature_offset: usize,
    pub tokens: usize,
}

impl VisualSpan {
    pub fn end(&self) -> usize {
        self.start + self.tokens
    }
}

#[derive(Debug, Clone)]
pub struct PreparedInput {
    pub tokens: Vec<u32>,
    pub positions: Vec<[usize; 3]>,
    pub images: Vec<Arc<PreparedImage>>,
    pub image_spans: Vec<VisualSpan>,
    pub next_position: usize,
    /// User message delimiters, in expanded KV rows.
    pub user_starts: Vec<usize>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RowIdentity {
    pub token: u32,
    pub position: [usize; 3],
    pub image: Option<([u8; 32], usize)>,
}
impl PreparedInput {
    pub fn text(tokens: Vec<u32>) -> Self {
        let next_position = tokens.len();
        let positions = (0..next_position).map(|p| [p; 3]).collect();
        Self {
            tokens,
            positions,
            images: vec![],
            image_spans: vec![],
            next_position,
            user_starts: Vec::new(),
        }
    }
    pub fn expand(
        tokens: Vec<u32>,
        images: Vec<Arc<PreparedImage>>,
        processor: &ImageProcessor,
    ) -> Result<Self> {
        Self::expand_with_user_starts(tokens, images, processor, &[])
    }

    pub fn expand_with_user_starts(
        tokens: Vec<u32>,
        images: Vec<Arc<PreparedImage>>,
        processor: &ImageProcessor,
        user_starts: &[usize],
    ) -> Result<Self> {
        ensure!(images.len() <= MAX_IMAGES, "too many prepared images");
        let mut result = Self::text(Vec::new());
        let mut images = images.into_iter().enumerate();
        let mut boundaries = user_starts.iter().copied().peekable();
        let mut pos = 0;
        for (i, &token) in tokens.iter().enumerate() {
            while boundaries.next_if_eq(&i).is_some() {
                result.user_starts.push(result.tokens.len());
            }
            ensure!(
                token != processor.video_token,
                "video inputs are unsupported"
            );
            if token != processor.image_token {
                result.tokens.push(token);
                result.positions.push([pos; 3]);
                pos += 1;
                continue;
            }
            let (local_id, image) = images
                .next()
                .context("image placeholder has no image content")?;
            image.validate()?;
            let image_index = result
                .images
                .iter()
                .position(|other| other.identity == image.identity)
                .unwrap_or_else(|| {
                    let index = result.images.len();
                    result.images.push(image.clone());
                    index
                });
            if let ProcessorLayout::MiniCpmV47(p) = &processor.layout {
                p.expand_image(&mut result, processor, local_id, image_index)?;
                continue;
            }
            ensure!(
                i > 0
                    && tokens[i - 1] == processor.vision_start
                    && tokens.get(i + 1) == Some(&processor.vision_end),
                "invalid image placeholder; use image content parts"
            );
            let ([_, h, w], _) = image.qwen35()?;
            let (h, w) = (h / 2, w / 2);
            result.image_spans.push(VisualSpan {
                start: result.tokens.len(),
                image_index,
                feature_offset: 0,
                tokens: h * w,
            });
            for y in 0..h {
                for x in 0..w {
                    result.tokens.push(token);
                    result.positions.push([pos, pos + y, pos + x]);
                }
            }
            pos += h.max(w);
        }
        while boundaries.next_if_eq(&tokens.len()).is_some() {
            result.user_starts.push(result.tokens.len());
        }
        ensure!(
            images.next().is_none(),
            "chat template did not render every image"
        );
        if let ProcessorLayout::MiniCpmV47(p) = &processor.layout {
            p.canvas_positions(&mut result, processor);
        } else {
            result.next_position = pos;
        }
        Ok(result)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.tokens.len() == self.positions.len(),
            "prepared token/position shape mismatch"
        );
        ensure!(self.images.len() <= MAX_IMAGES, "too many prepared images");
        ensure!(
            self.positions
                .iter()
                .flatten()
                .all(|p| *p < self.next_position),
            "invalid prepared RoPE coordinates"
        );
        let mut end = 0;
        for image in &self.images {
            image.validate()?;
        }
        for span in &self.image_spans {
            let image = self
                .images
                .get(span.image_index)
                .context("unknown image span index")?;
            ensure!(
                span.tokens > 0
                    && span.start >= end
                    && span
                        .start
                        .checked_add(span.tokens)
                        .is_some_and(|end| end <= self.tokens.len())
                    && span
                        .feature_offset
                        .checked_add(span.tokens)
                        .is_some_and(|end| end <= image.tokens()),
                "overlapping or out-of-range image span"
            );
            end = span.end();
        }
        Ok(())
    }
    pub(crate) fn row(&self, index: usize) -> RowIdentity {
        let image = self
            .image_spans
            .iter()
            .find(|s| (s.start..s.end()).contains(&index))
            .map(|s| {
                (
                    self.images[s.image_index].identity,
                    s.feature_offset + index - s.start,
                )
            });
        RowIdentity {
            token: self.tokens[index],
            position: self.positions[index],
            image,
        }
    }
}

/// Validate content and prepare images on the caller thread, without NPU work.
pub fn message_images(
    messages: &[Value],
    processor: Option<&ImageProcessor>,
) -> Result<Vec<Arc<PreparedImage>>> {
    let mut images = vec![];
    let mut bytes = 0;
    for message in messages {
        if let Some(parts) = message["content"].as_array() {
            for part in parts {
                match part["type"].as_str() {
                    Some("text") => {
                        ensure!(part["text"].is_string(), "text parts need text");
                    }
                    Some("image_url") => {
                        ensure!(
                            message["role"] == "user",
                            "images are supported in user messages only"
                        );
                        let processor = processor.context("this model does not support images")?;
                        ensure!(
                            images.len() < MAX_IMAGES,
                            "at most 8 images are supported per conversation"
                        );
                        let url = part["image_url"]["url"]
                            .as_str()
                            .context("image_url needs a URL string")?;
                        let (image, size) = processor.prepare_url(url)?;
                        bytes += size;
                        ensure!(
                            bytes <= crate::vision::processor_limit(),
                            "image content exceeds 16 MiB request limit"
                        );
                        images.push(Arc::new(image));
                    }
                    _ => anyhow::bail!("supported content part types are text and image_url"),
                }
            }
        }
    }
    Ok(images)
}
