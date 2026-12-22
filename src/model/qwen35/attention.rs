//! Qwen3.5 interleaved query/output-gate projection layout.
use anyhow::{Result, ensure};

use super::config::Config;
use crate::ops::norm;
use rayon::{ThreadPool, prelude::*};
use std::ops::Range;

/// One entry per physical row of the lane, reused across layers. The cache
/// key includes all three axes because visual positions can share a token index.
pub(super) struct Angles {
    positions: Vec<Option<[usize; 3]>>,
    values: Vec<f32>,
}

impl Angles {
    pub fn new(c: &Config, rows: usize) -> Self {
        Self {
            positions: vec![None; rows],
            values: vec![0.; rows * c.rope.rotary_dim()],
        }
    }

    pub fn allocated_bytes(&self) -> usize {
        self.positions.capacity() * size_of::<Option<[usize; 3]>>() + self.values.capacity() * 4
    }
}

pub(super) struct Qkv<'a> {
    pub query: &'a mut [f32],
    pub gate: &'a mut [f32],
    pub key: &'a mut [f32],
    pub value: &'a mut [f32],
}

impl Qkv<'_> {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        self,
        pool: &ThreadPool,
        c: &Config,
        norms: Option<&(Vec<f32>, Vec<f32>)>,
        mixed: &[f32],
        cache: &mut Angles,
        rows: Range<usize>,
        positions: &[[usize; 3]],
    ) -> Result<()> {
        ensure!(
            rows.len() == positions.len(),
            "M-RoPE input/position shape mismatch"
        );
        let q = c.num_attention_heads * c.head_dim;
        let kv = c.num_key_value_heads * c.head_dim;
        let width = 2 * (q + kv);
        let rotary = c.rope.rotary_dim();
        let values = &mut cache.values[rows.start * rotary..rows.end * rotary];
        let keys = &mut cache.positions[rows];
        type PrepareRow<'a> = (
            &'a [f32],
            &'a mut [f32],
            &'a mut [f32],
            &'a mut [f32],
            &'a mut [f32],
            &'a mut [f32],
            &'a mut Option<[usize; 3]>,
            &'a [usize; 3],
        );
        let apply = |(row, query, gate, key, value, angles, cached, &position): PrepareRow<'_>|
         -> Result<()> {
            split_query_gate(
                &row[..2 * q],
                c.head_dim,
                query,
                gate,
                norms.map(|(w, _)| (w.as_slice(), c.epsilon)),
            )?;
            let k = &row[2 * q..2 * q + kv];
            if let Some((_, weight)) = norms {
                norm::rms_norm(k, weight, c.epsilon, true, key)?;
            } else {
                key.copy_from_slice(k);
            }
            value.copy_from_slice(&row[2 * q + kv..]);
            if *cached != Some(position) {
                c.rope.angles(position, angles);
                *cached = Some(position);
            }
            c.rope.rotate(query, angles);
            c.rope.rotate(key, angles);
            Ok(())
        };
        if positions.len() == 1 {
            return apply((
                mixed,
                self.query,
                self.gate,
                self.key,
                self.value,
                values,
                &mut keys[0],
                &positions[0],
            ));
        }
        pool.install(|| {
            (
                mixed.par_chunks_exact(width),
                self.query.par_chunks_exact_mut(q),
                self.gate.par_chunks_exact_mut(q),
                self.key.par_chunks_exact_mut(kv),
                self.value.par_chunks_exact_mut(kv),
                values.par_chunks_exact_mut(rotary),
                keys.par_iter_mut(),
                positions.par_iter(),
            )
                .into_par_iter()
                .try_for_each(apply)
        })
    }
}

/// q_proj stores [query_head_0, gate_head_0, query_head_1, gate_head_1, ...].
pub fn split_query_gate(
    projected: &[f32],
    head_dim: usize,
    query: &mut [f32],
    gate: &mut [f32],
    norm: Option<(&[f32], f32)>,
) -> Result<()> {
    ensure!(
        head_dim > 0
            && query.len().is_multiple_of(head_dim)
            && query.len() == gate.len()
            && query.len().checked_mul(2) == Some(projected.len()),
        "query/gate shape mismatch"
    );
    for ((qg, q), g) in projected
        .chunks(2 * head_dim)
        .zip(query.chunks_mut(head_dim))
        .zip(gate.chunks_mut(head_dim))
    {
        if let Some((w, epsilon)) = norm {
            norm::rms_norm(&qg[..head_dim], w, epsilon, true, q)?;
        } else {
            q.copy_from_slice(&qg[..head_dim]);
        }
        g.copy_from_slice(&qg[head_dim..]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::activation;
    #[test]
    fn qkv_matches_split_norm_and_separate_rope_when_positions_change() -> Result<()> {
        let c = Config::parse(&serde_json::from_str(include_str!(
            "../../../llm_generated_docs/evidence/qwen35_mtp/official_config.json"
        ))?)?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let d = c.head_dim;
        let q = c.num_attention_heads * d;
        let kv = c.num_key_value_heads * d;
        let width = 2 * (q + kv);
        let mut angles = Angles::new(&c, 4);
        let norms = (vec![0.125; d], vec![-0.25; d]);
        for (positions, weights) in [
            (vec![[5; 3], [1, 2, 3], [7; 3]], Some(&norms)),
            (vec![[5; 3], [1, 2, 4], [7; 3]], None),
            (vec![[5, 0, 0]], Some(&norms)),
        ] {
            let rows = positions.len();
            let mixed: Vec<_> = (0..rows * width).map(|i| (i as f32 * 0.13).sin()).collect();
            let mut query = vec![0.; q * rows];
            let mut gate = query.clone();
            let mut key = vec![0.; kv * rows];
            let mut value = key.clone();
            Qkv {
                query: &mut query,
                gate: &mut gate,
                key: &mut key,
                value: &mut value,
            }
            .prepare(
                &pool,
                &c,
                weights,
                &mixed,
                &mut angles,
                1..rows + 1,
                &positions,
            )?;
            let mut expected_q = vec![];
            let mut expected_k = vec![];
            for (i, row) in mixed.chunks_exact(width).enumerate() {
                for (j, head) in row[..2 * q].chunks_exact(2 * d).enumerate() {
                    expected_q.extend_from_slice(&head[..d]);
                    assert_eq!(gate[i * q + j * d..][..d], head[d..]);
                }
                expected_k.extend_from_slice(&row[2 * q..2 * q + kv]);
                assert_eq!(value[i * kv..][..kv], row[2 * q + kv..]);
            }
            if let Some((qw, kw)) = weights {
                norm::rms_norm(&expected_q.clone(), qw, c.epsilon, true, &mut expected_q)?;
                norm::rms_norm(&expected_k.clone(), kw, c.epsilon, true, &mut expected_k)?;
            }
            c.rope
                .apply(&mut expected_q, c.num_attention_heads, &positions)?;
            c.rope
                .apply(&mut expected_k, c.num_key_value_heads, &positions)?;
            assert_eq!(query, expected_q);
            assert_eq!(key, expected_k);
        }
        Ok(())
    }

    #[test]
    fn per_head_query_gate_split_and_sigmoid_are_distinct_from_gdn_silu() {
        let qg = [1.0, 2.0, 30.0, 40.0, 5.0, 6.0, 70.0, 80.0];
        let mut q = [0.0; 4];
        let mut gate = q;
        split_query_gate(&qg, 2, &mut q, &mut gate, None).unwrap();
        assert_eq!(q, [1.0, 2.0, 5.0, 6.0]);
        assert_eq!(gate, [30.0, 40.0, 70.0, 80.0]);
        assert_eq!(activation::sigmoid(-1000.0), 0.0);
        assert_eq!(activation::sigmoid(1000.0), 1.0);
        assert_eq!(activation::softplus(1000.0), 1000.0);
        let mut attention = [2.0; 3];
        activation::sigmoid_gate(&mut attention, &[-1000.0, 0.0, 1000.0]).unwrap();
        assert_eq!(attention, [0.0, 1.0, 2.0]);
    }
}
