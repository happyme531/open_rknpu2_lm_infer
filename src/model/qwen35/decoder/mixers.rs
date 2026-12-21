use super::super::attention;
use super::super::timings::{Phase, Timings};
use super::{Buffers, Execution, LayerSeqState, MixerSpan, MixerWeights};
use crate::model::projection::Projection;
use crate::{layers::gated_delta::Projected, ops::activation};
use anyhow::Result;
use rayon::prelude::*;
use std::{ops::DerefMut, time::Instant};

impl MixerWeights {
    pub fn forward<'a, S: DerefMut<Target = LayerSeqState>>(
        &self,
        inputs: &Projection,
        w: &mut Buffers,
        e: &Execution<'_>,
        timings: &mut Timings,
        spans: impl Iterator<Item = MixerSpan<'a, S>>,
    ) -> Result<usize> {
        let Execution {
            config: c,
            cpu,
            rows,
            index,
            trace,
            verify,
            ..
        } = *e;
        let h = c.hidden_size;
        let attended_width = match self {
            MixerWeights::Recurrent(weights, gates) => {
                let gdn = c.gdn.expect("recurrent mixer dimensions");
                let (cw, vw, hv) = (gdn.conv_width(), gdn.value_width(), gdn.value_heads());
                let width = if gates.is_some() {
                    cw + vw
                } else {
                    cw + vw + 2 * hv
                };
                let (mixed, ab) = w.mixed[..rows * (cw + vw + 2 * hv)].split_at_mut(rows * width);
                let x = &w.normalized[..rows * h];
                timings.stage(Phase::Linear, "target GDN input projection", || {
                    if let Some(gates) = gates {
                        // Preserve the caller's execution lane for the NPU projection.
                        cpu.pool.in_place_scope(|scope| {
                            scope.spawn(|_| gates.run(x, ab));
                            inputs.run(x, mixed, rows, &mut w.scatter)
                        })
                    } else {
                        inputs.run(x, mixed, rows, &mut w.scatter)
                    }
                })?;
                for mut span in spans {
                    let LayerSeqState::Recurrent(state) = &mut *span.state else {
                        unreachable!("GDN layer must have recurrent sequence state");
                    };
                    let first = span.rows.start;
                    let end = span.rows.end;
                    let mixed = &mixed[first * width..end * width];
                    let (split_ms, copy_ms) = timings.stage(
                        Phase::Gdn,
                        "target GDN state",
                        || -> Result<(f64, f64)> {
                            let split_ms = if trace.enabled() {
                                let start = Instant::now();
                                let mut qkv = Vec::with_capacity(span.rows.len() * cw);
                                for row in mixed.chunks_exact(width) {
                                    qkv.extend_from_slice(&row[..cw]);
                                }
                                let split_ms = start.elapsed().as_secs_f64() * 1000.;
                                trace.save(span.position, index, "gdn_qkv", &qkv)?;
                                split_ms
                            } else {
                                0.
                            };
                            let input = if gates.is_some() {
                                Projected::from_split(
                                    gdn,
                                    span.rows.len(),
                                    mixed,
                                    &ab[first * 2 * hv..end * 2 * hv],
                                )?
                            } else {
                                Projected::from_merged(gdn, span.rows.len(), mixed)?
                            };
                            let output = &mut w.attended[first * vw..end * vw];
                            if verify {
                                output.copy_from_slice(state.verify(
                                    &cpu.pool,
                                    weights,
                                    input,
                                    &mut w.recurrent,
                                )?);
                            } else {
                                state.forward_into(
                                    &cpu.pool,
                                    weights,
                                    input,
                                    &mut w.recurrent,
                                    output,
                                )?;
                            }
                            Ok((split_ms, 0.))
                        },
                    )?;
                    timings.record_gdn_io(split_ms, copy_ms);
                }
                vw
            }
            MixerWeights::Attention { norms } => {
                let (q, kv) = (
                    c.num_attention_heads * c.head_dim,
                    c.num_key_value_heads * c.head_dim,
                );
                let width = 2 * q + 2 * kv;
                timings.stage(Phase::Linear, "target attention input projection", || {
                    inputs.run(
                        &w.normalized[..rows * h],
                        &mut w.mixed[..rows * width],
                        rows,
                        &mut w.scatter,
                    )
                })?;
                for span in spans {
                    let LayerSeqState::Attention(cache) = &*span.state else {
                        unreachable!("GQA layer must have attention sequence state");
                    };
                    let query = span.rows.start * q..span.rows.end * q;
                    let kv = span.rows.start * kv..span.rows.end * kv;
                    timings.stage(Phase::Cpu, "target QKV norm rope", || -> Result<()> {
                        attention::Qkv {
                            query: &mut w.query[query.clone()],
                            gate: &mut w.gate[query.clone()],
                            key: &mut w.key[kv.clone()],
                            value: &mut w.value[kv.clone()],
                        }
                        .prepare(
                            &cpu.pool,
                            c,
                            norms.as_ref(),
                            &w.mixed[span.rows.start * width..span.rows.end * width],
                            &mut w.angles,
                            span.rows.clone(),
                            span.rope,
                        )?;
                        trace.save(span.position, index, "query", &w.query[query.clone()])?;
                        trace.save(span.position, index, "key", &w.key[kv.clone()])?;
                        trace.save(span.position, index, "value", &w.value[kv.clone()])?;
                        Ok(())
                    })?;
                    timings.stage(Phase::Attention, "target attention", || {
                        cache.run(
                            &w.query[query.clone()],
                            &w.key[kv.clone()],
                            &w.value[kv],
                            &mut w.attended[query],
                            span.rows.len(),
                            span.position,
                        )
                    })?;
                }
                if verify && rows > 1 {
                    timings.record_attention_verification(rows);
                }
                timings.stage(Phase::Cpu, "target attention gate", || {
                    let output = &mut w.attended[..rows * q];
                    let gate = &w.gate[..rows * q];
                    if rows <= 1 || cpu.pool.current_num_threads() == 1 {
                        return activation::sigmoid_gate(output, gate);
                    }
                    cpu.pool.install(|| {
                        output
                            .par_chunks_mut(q)
                            .zip(gate.par_chunks(q))
                            .try_for_each(|(out, g)| activation::sigmoid_gate(out, g))
                    })
                })?;
                q
            }
        };
        Ok(attended_width)
    }
}
