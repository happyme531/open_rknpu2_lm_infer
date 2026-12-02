use super::{ImageProcessor, MAX_IMAGES, PreparedImage, VisionLayout};
use crate::input::PreparedInput;
use anyhow::{Context, Result, ensure};
use std::sync::Arc;

impl ImageProcessor {
    pub(crate) fn expand_prompt(
        &self,
        tokens: Vec<u32>,
        images: Vec<Arc<PreparedImage>>,
        user_starts: &[usize],
    ) -> Result<PreparedInput> {
        ensure!(images.len() <= MAX_IMAGES, "too many prepared images");
        let mut result = PreparedInput::text(Vec::new());
        let mut images = images.into_iter().enumerate();
        let mut boundaries = user_starts.iter().copied().peekable();
        let mut pos = 0;
        for (i, &token) in tokens.iter().enumerate() {
            while boundaries.next_if_eq(&i).is_some() {
                result.user_starts.push(result.tokens.len());
            }
            ensure!(token != self.video_token, "video inputs are unsupported");
            if token != self.image_token {
                result.tokens.push(token);
                result.positions.push([pos; 3]);
                pos += 1;
                continue;
            }
            let (_local_id, image) = images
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
            match &self.layout {
                VisionLayout::Qwen35(_) => {
                    pos = super::qwen35::expand_image(
                        &mut result,
                        self,
                        &tokens,
                        i,
                        image_index,
                        pos,
                    )?;
                }
                #[cfg(feature = "model-minicpmv47")]
                VisionLayout::MiniCpmV47(p) => {
                    p.expand_image(&mut result, self, _local_id, image_index)?
                }
            }
        }
        while boundaries.next_if_eq(&tokens.len()).is_some() {
            result.user_starts.push(result.tokens.len());
        }
        ensure!(
            images.next().is_none(),
            "chat template did not render every image"
        );
        match &self.layout {
            VisionLayout::Qwen35(_) => result.next_position = pos,
            #[cfg(feature = "model-minicpmv47")]
            VisionLayout::MiniCpmV47(p) => p.canvas_positions(&mut result, self),
        }
        Ok(result)
    }
}
