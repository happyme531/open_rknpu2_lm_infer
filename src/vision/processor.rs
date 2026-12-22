use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader};
use serde_json::Value;
use std::{io::Cursor, path::Path};

use super::{
    ImageDetail, ImageProcessor, MAX_IMAGE_BYTES, PreparedImage, VisionFamily, VisionLayout,
};

impl ImageProcessor {
    pub fn load(path: &Path) -> Result<Option<Self>> {
        let root: Value = serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
        Self::from_config(path, &root, None)
    }

    pub(crate) fn from_config(
        path: &Path,
        root: &Value,
        tokenizer: Option<(&tokenizers::Tokenizer, &Value)>,
    ) -> Result<Option<Self>> {
        #[cfg(not(feature = "model-minicpmv47"))]
        let _ = tokenizer;
        let Some(family) = VisionFamily::from_config(root) else {
            return Ok(None);
        };
        let config_path = path.join("preprocessor_config.json");
        let bytes = match std::fs::read(&config_path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error).with_context(|| config_path.display().to_string()),
        };
        let p: Value =
            serde_json::from_slice(&bytes).with_context(|| config_path.display().to_string())?;
        let id = |key: &str| required_id(root, key);
        let (vision_start, vision_end, layout) = match family {
            #[cfg(feature = "model-minicpmv47")]
            VisionFamily::MiniCpmV47 => {
                let owned;
                let tokens = if !p["use_image_id"].as_bool().unwrap_or(true) {
                    None
                } else if tokenizer.is_some() {
                    tokenizer
                } else {
                    owned = (
                        tokenizers::Tokenizer::from_file(path.join("tokenizer.json"))
                            .map_err(|e| anyhow::anyhow!("load image ID tokenizer: {e}"))?,
                        serde_json::from_slice(&std::fs::read(
                            path.join("tokenizer_config.json"),
                        )?)?,
                    );
                    Some((&owned.0, &owned.1))
                };
                (
                    id("image_start_id")?,
                    id("image_end_id")?,
                    VisionLayout::MiniCpmV47(super::minicpmv47::Processor::load(root, &p, tokens)?),
                )
            }
            VisionFamily::Qwen35 => (
                id("vision_start_token_id")?,
                id("vision_end_token_id")?,
                VisionLayout::Qwen35(super::qwen35::Processor::load(&p)?),
            ),
        };
        let normalization = |key: &str| -> Result<[f32; 3]> {
            #[cfg(feature = "model-minicpmv47")]
            if p[key].is_null() && family == VisionFamily::MiniCpmV47 {
                return Ok([0.5; 3]);
            }
            Ok(serde_json::from_value(p[key].clone())?)
        };
        let mean = normalization("image_mean")?;
        let std = normalization("image_std")?;
        ensure!(
            mean.iter().all(|x| x.is_finite()) && std.iter().all(|x| x.is_finite() && *x > 0.0),
            "invalid image normalization"
        );
        Ok(Some(Self {
            image_token: id("image_token_id")?,
            vision_start,
            vision_end,
            video_token: id("video_token_id")?,
            layout,
            mean,
            std,
        }))
    }
    pub(crate) fn preset_rows(&self) -> Vec<usize> {
        match &self.layout {
            VisionLayout::Qwen35(_) => vec![256, 384, 1024],
            #[cfg(feature = "model-minicpmv47")]
            VisionLayout::MiniCpmV47(p) => p.preset_rows(),
        }
    }

    pub fn prepare_url(&self, url: &str) -> Result<(PreparedImage, usize)> {
        self.prepare_url_with_detail(url, ImageDetail::Auto)
    }
    pub(crate) fn prepare_url_with_detail(
        &self,
        url: &str,
        detail: ImageDetail,
    ) -> Result<(PreparedImage, usize)> {
        // MiniCPM-V uses its own slicing policy and only supports auto.
        #[cfg(feature = "model-minicpmv47")]
        if matches!(self.layout, VisionLayout::MiniCpmV47(_)) && detail != ImageDetail::Auto {
            anyhow::bail!("MiniCPM-V only supports image detail=auto");
        }
        let bytes = decode_data_url(url)?;
        Ok((self.prepare_with_detail(&bytes, detail)?, bytes.len()))
    }
    pub fn prepare(&self, bytes: &[u8]) -> Result<PreparedImage> {
        self.prepare_with_detail(bytes, ImageDetail::Auto)
    }
    fn prepare_with_detail(&self, bytes: &[u8], detail: ImageDetail) -> Result<PreparedImage> {
        ensure!(
            bytes.len() <= MAX_IMAGE_BYTES,
            "image exceeds 8 MiB encoded limit"
        );
        let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
        ensure!(
            matches!(reader.format(), Some(ImageFormat::Png | ImageFormat::Jpeg)),
            "images must be PNG or JPEG"
        );
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(32768);
        limits.max_image_height = Some(32768);
        limits.max_alloc = Some(128 * 1024 * 1024);
        reader.limits(limits);
        let mut decoder = reader.into_decoder().context("decode image header")?;
        let orientation = decoder.orientation().context("read image orientation")?;
        let mut decoded = DynamicImage::from_decoder(decoder).context("decode image")?;
        decoded.apply_orientation(orientation);
        let decoded = decoded.to_rgb8();
        match &self.layout {
            VisionLayout::Qwen35(p) => p.prepare(decoded, self.mean, self.std, detail),
            #[cfg(feature = "model-minicpmv47")]
            VisionLayout::MiniCpmV47(p) => p.prepare(decoded, self.mean, self.std),
        }
    }
}

pub(super) fn required_id(config: &Value, key: &str) -> Result<u32> {
    config[key]
        .as_u64()
        .and_then(|x| u32::try_from(x).ok())
        .with_context(|| format!("missing {key}"))
}

pub fn decode_data_url(url: &str) -> Result<Vec<u8>> {
    let (header, encoded) = url
        .split_once(',')
        .context("image_url must be an inline PNG/JPEG base64 data URL")?;
    ensure!(
        matches!(header, "data:image/png;base64" | "data:image/jpeg;base64"),
        "image_url must be an inline PNG/JPEG base64 data URL; remote URLs are unsupported"
    );
    ensure!(
        encoded.len() <= MAX_IMAGE_BYTES.div_ceil(3) * 4,
        "image exceeds 8 MiB encoded limit"
    );
    let bytes = STANDARD.decode(encoded).context("invalid image base64")?;
    ensure!(
        bytes.len() <= MAX_IMAGE_BYTES,
        "image exceeds 8 MiB encoded limit"
    );
    Ok(bytes)
}
pub fn data_url(path: &Path) -> Result<String> {
    let len = std::fs::metadata(path)?.len();
    ensure!(
        len <= MAX_IMAGE_BYTES as u64,
        "image exceeds 8 MiB encoded limit"
    );
    let bytes = std::fs::read(path)?;
    let mime = match image::guess_format(&bytes)? {
        ImageFormat::Png => "image/png",
        ImageFormat::Jpeg => "image/jpeg",
        _ => anyhow::bail!("images must be PNG or JPEG"),
    };
    Ok(format!("data:{mime};base64,{}", STANDARD.encode(bytes)))
}
