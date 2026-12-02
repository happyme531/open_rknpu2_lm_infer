//! Logical checkpoint tensor mapping, independent of storage bit width.
use super::config::{Config, ExpertLayout, LayerType, Routing};
use serde::Serialize;

impl Config {
    /// Logical tensors before compressed-tensors storage expansion. A supplied
    /// lm_head takes precedence over embedding sharing, including quantized heads.
    pub fn text_tensors(&self, has_lm_head: bool) -> Vec<TensorSpec> {
        let mut specs = Vec::new();
        let mut add = |name: String, shape: Vec<usize>, linear: bool| {
            specs.push(TensorSpec {
                name,
                shape,
                linear,
            });
        };
        let h = self.hidden_size;
        add(
            format!("{}.embed_tokens.weight", self.text_prefix),
            vec![self.vocab_size, h],
            false,
        );
        add(format!("{}.norm.weight", self.text_prefix), vec![h], false);
        if has_lm_head || !self.tie_word_embeddings {
            add("lm_head.weight".into(), vec![self.vocab_size, h], true);
        }
        for (i, kind) in self.layers.iter().enumerate() {
            self.layer_tensors(
                i,
                &format!("{}.layers.{i}", self.text_prefix),
                *kind,
                &mut add,
            );
        }
        if self.mtp_layers > 0 {
            for name in ["norm", "pre_fc_norm_hidden", "pre_fc_norm_embedding"] {
                add(format!("mtp.{name}.weight"), vec![h], false);
            }
            add("mtp.fc.weight".into(), vec![h, 2 * h], true);
            if self.mtp_dedicated_embeddings {
                add(
                    "mtp.embed_tokens.weight".into(),
                    vec![self.vocab_size, h],
                    false,
                );
            }
            for i in 0..self.mtp_layers {
                self.layer_tensors(
                    i,
                    &format!("mtp.layers.{i}"),
                    LayerType::FullAttention,
                    &mut add,
                );
            }
        }
        specs
    }

    fn layer_tensors(
        &self,
        index: usize,
        prefix: &str,
        kind: LayerType,
        add: &mut impl FnMut(String, Vec<usize>, bool),
    ) {
        let h = self.hidden_size;
        for name in ["input_layernorm", "post_attention_layernorm"] {
            add(format!("{prefix}.{name}.weight"), vec![h], false);
        }
        if let Some((m, _)) = self.routed_layer(index) {
            let p = format!("{prefix}.mlp");
            add(format!("{p}.gate.weight"), vec![m.experts, h], false);
            if matches!(m.routing, Routing::Sigmoid { .. }) {
                add(
                    format!("{p}.gate.e_score_correction_bias"),
                    vec![m.experts],
                    false,
                );
            }
            if m.shared_gate {
                add(format!("{p}.shared_expert_gate.weight"), vec![1, h], false);
            }
            let mut mlp = |name: &str, f| {
                for (proj, n, k) in [("gate_proj", f, h), ("up_proj", f, h), ("down_proj", h, f)] {
                    add(format!("{name}.{proj}.weight"), vec![n, k], true);
                }
            };
            mlp(
                &format!("{p}.{}", m.layout.shared_name()),
                m.shared_intermediate,
            );
            match m.layout {
                ExpertLayout::Individual => {
                    for i in 0..m.experts {
                        mlp(&format!("{p}.experts.{i}"), m.intermediate);
                    }
                }
                ExpertLayout::Stacked => {
                    add(
                        format!("{p}.experts.gate_up_proj"),
                        vec![m.experts, 2 * m.intermediate, h],
                        true,
                    );
                    add(
                        format!("{p}.experts.down_proj"),
                        vec![m.experts, h, m.intermediate],
                        true,
                    );
                }
            }
        } else {
            for (name, n, k) in [
                ("gate_proj", self.intermediate_size, h),
                ("up_proj", self.intermediate_size, h),
                ("down_proj", h, self.intermediate_size),
            ] {
                add(format!("{prefix}.mlp.{name}.weight"), vec![n, k], true);
            }
        }
        match kind {
            LayerType::FullAttention => {
                for (name, n, k) in [
                    ("q_proj", self.num_attention_heads * self.head_dim * 2, h),
                    ("k_proj", self.num_key_value_heads * self.head_dim, h),
                    ("v_proj", self.num_key_value_heads * self.head_dim, h),
                    ("o_proj", h, self.num_attention_heads * self.head_dim),
                ] {
                    add(
                        format!("{prefix}.self_attn.{name}.weight"),
                        vec![n, k],
                        true,
                    );
                }
                if self.qk_norm {
                    for name in ["q_norm", "k_norm"] {
                        add(
                            format!("{prefix}.self_attn.{name}.weight"),
                            vec![self.head_dim],
                            false,
                        );
                    }
                }
            }
            LayerType::LinearAttention => {
                let gdn = self.gdn.unwrap();
                let p = format!("{prefix}.linear_attn");
                for (name, n, k) in [
                    ("in_proj_qkv", gdn.conv_width(), h),
                    ("in_proj_z", gdn.value_width(), h),
                    ("in_proj_a", gdn.value_heads, h),
                    ("in_proj_b", gdn.value_heads, h),
                    ("out_proj", h, gdn.value_width()),
                ] {
                    add(format!("{p}.{name}.weight"), vec![n, k], true);
                }
                add(
                    format!("{p}.conv1d.weight"),
                    vec![gdn.conv_width(), 1, self.conv_kernel],
                    false,
                );
                add(format!("{p}.norm.weight"), vec![gdn.value_dim], false);
                for name in ["A_log", "dt_bias"] {
                    add(format!("{p}.{name}"), vec![gdn.value_heads], false);
                }
            }
        }
    }
}

#[derive(Debug, Serialize)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
    /// Linear modules may be quantized or explicitly retained as floating point.
    pub linear: bool,
}
