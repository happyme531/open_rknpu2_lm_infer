//! MiniCPM5 checkpoint metadata for the shared gated decoder.
use super::config::{ExpertLayout, MoeConfig, Routing, dimension};
use anyhow::{Context, Result, ensure};
use serde_json::Value;

pub(super) fn parse_experts(v: &Value) -> Result<MoeConfig> {
    ensure!(
        v["use_gated_attention"] == true
            && v["n_group"].as_u64().unwrap_or(1) == 1
            && v["topk_group"].as_u64().unwrap_or(1) == 1,
        "MiniCPM5 requires gated attention and single-group routing"
    );
    let intermediate = dimension(v, "moe_intermediate_size")?;
    let dense_layers = v["first_k_dense_replace"]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .context("missing or invalid first_k_dense_replace")?;
    let experts = dimension(v, "n_routed_experts")?;
    let top_k = dimension(v, "num_experts_per_tok")?;
    let scale = v["routed_scaling_factor"]
        .as_f64()
        .context("missing routed_scaling_factor")? as f32;
    let normalize = v
        .get("norm_topk_prob")
        .map_or(Some(true), Value::as_bool)
        .context("invalid norm_topk_prob")?;
    ensure!(
        dense_layers <= dimension(v, "num_hidden_layers")?
            && top_k <= experts
            && scale.is_finite()
            && scale > 0.,
        "invalid MiniCPM5 expert configuration"
    );
    Ok(MoeConfig {
        dense_layers,
        experts,
        top_k,
        intermediate,
        shared_intermediate: intermediate
            .checked_mul(dimension(v, "n_shared_experts")?)
            .context("shared expert width overflow")?,
        routing: Routing::Sigmoid { scale, normalize },
        layout: ExpertLayout::Individual,
        shared_gate: false,
    })
}

#[cfg(test)]
mod tests {
    use super::super::config::{Config, LayerType};
    #[test]
    fn midtrain_tensor_contract() {
        let raw = serde_json::from_str(include_str!(
            "../../../tests/fixtures/minicpm5_moe/config.json"
        ))
        .unwrap();
        let c = Config::parse(&raw).unwrap();
        assert_eq!(c.layers, vec![LayerType::FullAttention; 28]);
        assert!(c.gdn.is_none());
        assert!(!c.zero_centered_norm && !c.qk_norm);
        assert!(c.routed_layer(0).is_none());
        assert_eq!(c.routed_layer(1).unwrap().1, 0);
        assert_eq!(c.routed_layer(27).unwrap().1, 26);
        assert_eq!(c.rope.rotary_dim(), 128);
        let m = c.moe().unwrap();
        assert_eq!(
            (
                m.dense_layers,
                m.experts,
                m.top_k,
                m.shared_intermediate,
                m.intermediate
            ),
            (1, 160, 16, 512, 512)
        );
        let specs = c.text_tensors(true);
        assert_eq!(specs.len(), 3 + 9 + 27 * (6 + 2 + 3 * 161));
        let shape = |name: &str| &specs.iter().find(|s| s.name == name).unwrap().shape;
        assert_eq!(
            shape("model.layers.0.self_attn.q_proj.weight"),
            &[8192, 2048]
        );
        assert_eq!(shape("model.layers.0.mlp.down_proj.weight"), &[2048, 8192]);
        assert_eq!(
            shape("model.layers.27.mlp.experts.159.down_proj.weight"),
            &[2048, 512]
        );
        assert_eq!(
            shape("model.layers.27.mlp.gate.e_score_correction_bias"),
            &[160]
        );
    }
}
