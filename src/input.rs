//! Prepared multimodal input. KV rows, RoPE coordinates and image identities
//! are distinct; NPU batch padding is never represented here.
use crate::vision::{ImageDetail, ImageProcessor, MAX_IMAGES, PreparedImage};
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
        processor.expand_prompt(tokens, images, user_starts)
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
                        // The API validates detail. Missing values keep the default resize policy.
                        let detail = match part["image_url"]["detail"].as_str() {
                            Some("low") => ImageDetail::Low,
                            Some("high") => ImageDetail::High,
                            _ => ImageDetail::Auto,
                        };
                        let (image, size) = processor.prepare_url_with_detail(url, detail)?;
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
