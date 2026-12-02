use super::super::config::{MoeConfig, Routing};
use crate::{
    model::{
        checkpoint::{QuantLoader, Tensor},
        cpu::Cpu,
    },
    ops::activation::sigmoid,
};
use anyhow::{Result, ensure};

pub(super) struct Router {
    weight: Tensor,
    bias: Option<Vec<f32>>,
    routing: Routing,
    pub(super) top: usize,
}

impl Router {
    pub(super) fn load(loader: &QuantLoader, p: &str, h: usize, m: &MoeConfig) -> Result<Self> {
        let weight = loader.store.get(&format!("{p}.mlp.gate.weight"))?;
        weight.require_shape(&[m.experts, h], "MoE router")?;
        ensure!(weight.floating(), "MoE router must be floating");
        let bias = if matches!(m.routing, Routing::Sigmoid { .. }) {
            let bias = loader
                .store
                .get(&format!("{p}.mlp.gate.e_score_correction_bias"))?;
            bias.require_shape(&[m.experts], "MoE router correction bias")?;
            Some(bias.floats()?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            routing: m.routing,
            top: m.top_k,
        })
    }

    pub(super) fn run(&self, cpu: &Cpu, input: &[f32], results: &mut Routes) {
        let [experts, h] = self.weight.shape[..] else {
            unreachable!("validated router dimensions");
        };
        let rows = input.len() / h;
        results.logits.resize(rows * experts, 0.);
        results.ids.clear();
        results.weights.clear();
        cpu.dense_head_batch(&self.weight, input, &mut results.logits);
        for row in results.logits.chunks_exact_mut(experts) {
            select(
                row,
                self.bias.as_deref(),
                self.routing,
                self.top,
                &mut results.order,
                &mut results.ids,
                &mut results.weights,
            );
        }
    }
}

#[derive(Default)]
pub(super) struct Routes {
    logits: Vec<f32>,
    order: Vec<usize>,
    pub(super) ids: Vec<i32>,
    pub(super) weights: Vec<f32>,
}

impl Routes {
    pub(super) fn allocated_bytes(&self) -> usize {
        (self.logits.capacity() + self.ids.capacity() + self.weights.capacity()) * 4
            + self.order.capacity() * size_of::<usize>()
    }
}

fn select(
    scores: &mut [f32],
    bias: Option<&[f32]>,
    routing: Routing,
    top: usize,
    order: &mut Vec<usize>,
    ids: &mut Vec<i32>,
    weights: &mut Vec<f32>,
) {
    debug_assert!(
        scores.iter().all(|v| v.is_finite()),
        "nonfinite router logits"
    );
    order.clear();
    order.extend(0..scores.len());
    let unbiased =
        |scores: &[f32], a: usize, b: usize| scores[b].total_cmp(&scores[a]).then(a.cmp(&b));
    let start = weights.len();
    match routing {
        Routing::Softmax => {
            order.sort_unstable_by(|&a, &b| unbiased(scores, a, b));
            let max = scores[order[0]];
            weights.extend(order[..top].iter().map(|&id| (scores[id] - max).exp()));
            let sum: f32 = weights[start..].iter().sum();
            for weight in &mut weights[start..] {
                *weight /= sum;
            }
        }
        Routing::Sigmoid { scale, normalize } => {
            let bias = bias.expect("sigmoid router correction bias");
            scores.iter_mut().for_each(|s| *s = sigmoid(*s));
            order.select_nth_unstable_by(top - 1, |&a, &b| {
                (scores[b] + bias[b])
                    .total_cmp(&(scores[a] + bias[a]))
                    .then(a.cmp(&b))
            });
            let selected = &mut order[..top];
            // Sum in checkpoint expert order. Place the strongest unbiased
            // route first so pruning preserves it even with correction bias.
            selected.sort_unstable();
            let sum = if normalize {
                selected.iter().map(|&id| scores[id]).sum::<f32>() + 1e-20
            } else {
                1.
            };
            selected.sort_unstable_by(|&a, &b| unbiased(scores, a, b));
            weights.extend(selected.iter().map(|&id| scores[id] / sum * scale));
        }
    }
    ids.extend(order[..top].iter().map(|&id| id as i32));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::experts::pruning;
    #[test]
    fn routing_is_normalized_over_selected_experts() {
        let mut r = Routes::default();
        select(
            &mut [-100., 1., 3., 2.],
            None,
            Routing::Softmax,
            2,
            &mut r.order,
            &mut r.ids,
            &mut r.weights,
        );
        assert_eq!(r.ids, [2, 3]);
        assert!((r.weights[0] - 1. / (1. + (-1f32).exp())).abs() < 1e-6);
        assert!((r.weights.iter().sum::<f32>() - 1.).abs() < 1e-6);
    }

    #[test]
    fn sigmoid_bias_selects_sixteen_routes_and_pruning_keeps_strongest_weight() {
        let mut r = Routes::default();
        let mut logits = [-2.; 17];
        logits[0] = 2.;
        logits[16] = 3.;
        let mut bias = [0.; 17];
        bias[15] = 2.;
        bias[16] = -2.;
        select(
            &mut logits,
            Some(&bias),
            Routing::Sigmoid {
                scale: 2.5,
                normalize: true,
            },
            16,
            &mut r.order,
            &mut r.ids,
            &mut r.weights,
        );
        assert_eq!(r.ids, (0..16).collect::<Vec<_>>());
        let expected = 2.5 * sigmoid(2.) / (sigmoid(2.) + 15. * sigmoid(-2.));
        assert!((r.weights[0] - expected).abs() < 1e-6);
        assert!((r.weights.iter().sum::<f32>() - 2.5).abs() < 1e-6);
        pruning::apply(&mut r.weights, 1.);
        assert_eq!(r.weights.iter().filter(|&&w| w > 0.).count(), 1);
    }
}
