//! Compiled model-family entry points. Families may share a decoder architecture.
use super::{
    LanguageModel, ModelOptions, SpeculativeType,
    batch::{BatchConfig, BatchModel},
};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::path::Path;

type BatchLoad = fn(ModelOptions, BatchConfig, Value) -> Result<Box<dyn BatchModel>>;

pub(super) struct Decoder {
    pub load: fn(ModelOptions, Value) -> Result<Box<dyn LanguageModel>>,
    pub batch: Option<BatchLoad>,
    pub speculative: &'static [SpeculativeType],
    pub supports_streaming: fn(&Value) -> bool,
}

pub(super) struct Family {
    name: &'static str,
    model_types: &'static [&'static str],
    pub decoder: &'static Decoder,
}

#[cfg(any(
    feature = "model-qwen3",
    feature = "model-llama",
    feature = "model-granite"
))]
const DENSE: Decoder = Decoder {
    load: |options, root| {
        Ok(Box::new(super::dense::Dense::load_mode(
            options, None, root,
        )?))
    },
    batch: Some(|options, batch, root| {
        Ok(Box::new(super::dense::Dense::load_mode(
            options,
            Some(batch),
            root,
        )?))
    }),
    speculative: &[],
    supports_streaming: |_| false,
};

#[cfg(feature = "backend-qwen35")]
const QWEN35: Decoder = Decoder {
    load: |options, root| {
        Ok(Box::new(super::qwen35::Qwen35::load_from_config(
            options, root,
        )?))
    },
    batch: Some(|options, batch, root| {
        Ok(Box::new(super::qwen35::Qwen35::load_batch(
            options, batch, root,
        )?))
    }),
    speculative: &[
        SpeculativeType::DraftMtp,
        SpeculativeType::DraftDflash,
        SpeculativeType::DraftDspark,
    ],
    supports_streaming: |root| {
        super::qwen35::config::Config::parse(root).is_ok_and(|config| config.moe().is_some())
    },
};

#[cfg(feature = "model-ling3tiny")]
const LING3TINY: Decoder = Decoder {
    load: |options, root| {
        Ok(Box::new(super::ling3tiny::Ling3Tiny::load_from_config(
            options, root,
        )?))
    },
    batch: None,
    speculative: &[],
    supports_streaming: |_| true,
};

const FAMILIES: &[Family] = &[
    #[cfg(feature = "model-qwen3")]
    Family {
        name: "qwen3",
        model_types: &["qwen3", "qwen2"],
        decoder: &DENSE,
    },
    #[cfg(feature = "model-llama")]
    Family {
        name: "llama",
        model_types: &["llama"],
        decoder: &DENSE,
    },
    #[cfg(feature = "model-granite")]
    Family {
        name: "granite",
        model_types: &["granite"],
        decoder: &DENSE,
    },
    #[cfg(feature = "model-qwen35")]
    Family {
        name: "qwen35",
        model_types: &["qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"],
        decoder: &QWEN35,
    },
    #[cfg(feature = "model-minicpm5-moe")]
    Family {
        name: "minicpm5-moe",
        model_types: &["minicpm5_moe"],
        decoder: &Decoder {
            speculative: &[SpeculativeType::DraftDspark],
            ..QWEN35
        },
    },
    #[cfg(feature = "model-minicpmv47")]
    Family {
        name: "minicpmv47",
        model_types: &["minicpmv4_7"],
        decoder: &QWEN35,
    },
    #[cfg(feature = "model-ling3tiny")]
    Family {
        name: "ling3tiny",
        model_types: &["bailing_hybrid"],
        decoder: &LING3TINY,
    },
];

pub fn build_info() -> Value {
    json!({
        "project_name": crate::PROJECT_NAME,
        "version": env!("CARGO_PKG_VERSION"),
        "model_families": FAMILIES.iter().map(|f| json!({"name":f.name,"model_types":f.model_types})).collect::<Vec<_>>(),
        "capabilities": {"vision":cfg!(feature = "vision-encoder"),"draft_dflash":true}
    })
}

pub(super) fn require(config: &Value) -> Result<&'static Family> {
    let kind = config["model_type"]
        .as_str()
        .context("model config requires model_type")?;
    FAMILIES.iter().find(|f| f.model_types.contains(&kind)).with_context(|| {
        let enabled = FAMILIES.iter().map(|f| f.name).collect::<Vec<_>>().join(", ");
        format!("model architecture {kind:?} is not enabled in this build; compiled families: {enabled}")
    })
}

/// Reject excluded families before tokenizers, weights or device initialization.
pub fn ensure_enabled(path: &Path) -> Result<()> {
    enabled_config(path).map(|_| ())
}

pub(crate) fn enabled_config(path: &Path) -> Result<Value> {
    let config = super::read_config(path)?;
    require(&config)?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn family_aliases_follow_build_features() {
        for (types, enabled) in [
            (&["qwen3"][..], cfg!(feature = "model-qwen3")),
            (&["llama"][..], cfg!(feature = "model-llama")),
            (&["granite"][..], cfg!(feature = "model-granite")),
            (
                &["qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"][..],
                cfg!(feature = "model-qwen35"),
            ),
            (&["minicpm5_moe"][..], cfg!(feature = "model-minicpm5-moe")),
            (&["minicpmv4_7"][..], cfg!(feature = "model-minicpmv47")),
            (&["bailing_hybrid"][..], cfg!(feature = "model-ling3tiny")),
        ] {
            for kind in types {
                assert_eq!(
                    require(&json!({"model_type":kind})).is_ok(),
                    enabled,
                    "{kind}"
                );
            }
        }
        assert!(require(&json!({"model_type":"unknown"})).is_err());
        assert!(require(&json!({})).is_err());
    }

    #[test]
    fn excluded_checkpoint_fails_before_tokenizer_or_device() -> Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("config.json"),
            br#"{"model_type":"not_in_this_build"}"#,
        )?;
        let error = ensure_enabled(dir.path()).unwrap_err().to_string();
        assert!(error.contains("not enabled in this build"));
        assert!(!error.contains("tokenizer"));
        Ok(())
    }
}
