//! Routed FFN orchestration, independent of checkpoint storage and weight paging.
use super::{
    config::Config,
    decoder::{Buffers, Execution},
    timings::{Phase, Timings},
};
use crate::{
    model::{
        checkpoint::{QuantLoader, Tensor},
        cpu::Cpu,
        experts::{
            DECODE_BATCH_MAX_ROWS,
            paged::{Paged, Paging},
            pruning,
            store::Store,
        },
        projection::{Linear, Projection},
    },
    npu::{Backend, Moe},
};
use anyhow::{Context, Result, ensure};
use std::sync::Arc;

mod routing;
use routing::{Router, Routes};

enum Bank {
    Resident(Moe),
    Paged(Box<Paged>),
    Projected(Vec<Mlp>),
}

pub(super) struct Storage<'a> {
    pub options: &'a crate::model::ModelOptions,
    pub store: Option<&'a Arc<Store>>,
    pub paging: Option<&'a Paging>,
    pub grouped: bool,
}

pub(super) struct Routed {
    router: Router,
    shared_gate: Option<Tensor>,
    experts: Bank,
    prediction: Option<(Router, usize)>,
    shared: Mlp,
    h: usize,
    top: usize,
    min_weight: f32,
    pruning: pruning::Stats,
    pruning_decode: pruning::Stats,
}

// Keep the original grouping for configurations wider than the W4 kernel.
fn resident_width(top: usize) -> usize {
    if top <= 16 { top } else { 8 }
}

struct Mlp {
    gate_up: Projection,
    down: Linear,
    width: usize,
}

impl Mlp {
    fn load(
        backend: &Backend,
        loader: &Arc<QuantLoader>,
        cpu: &Cpu,
        p: &str,
        h: usize,
        f: usize,
    ) -> Result<Self> {
        Ok(Self {
            gate_up: Projection::load(
                backend,
                loader,
                cpu,
                vec![(format!("{p}.gate_proj"), f), (format!("{p}.up_proj"), f)],
                h,
            )?,
            down: Linear::load(backend, loader, cpu, &format!("{p}.down_proj"), h, f)?,
            width: f,
        })
    }
}

#[derive(Default)]
pub(super) struct Scratch {
    routes: Routes,
    predicted: Routes,
    original: Vec<f32>,
    ids: Vec<i32>,
    weights: Vec<f32>,
    selected: Vec<f32>,
    projected: Vec<f32>,
    gate_up: Vec<f32>,
    middle: Vec<f32>,
    scatter: Vec<f32>,
    assignments: Vec<Vec<(usize, f32)>>,
}

impl Scratch {
    pub(super) fn allocated_bytes(&self) -> usize {
        self.routes.allocated_bytes()
            + self.predicted.allocated_bytes()
            + [
                &self.original,
                &self.weights,
                &self.selected,
                &self.projected,
                &self.gate_up,
                &self.middle,
                &self.scatter,
            ]
            .iter()
            .map(|v| v.capacity() * 4)
            .sum::<usize>()
            + self.ids.capacity() * 4
            + self.assignments.capacity() * size_of::<Vec<(usize, f32)>>()
            + self
                .assignments
                .iter()
                .map(|v| v.capacity() * size_of::<(usize, f32)>())
                .sum::<usize>()
    }
}

impl Bank {
    fn execute(
        &mut self,
        cpu: &Cpu,
        input: &[f32],
        output: &mut [f32],
        rows: usize,
        scratch: &mut Scratch,
    ) -> Result<()> {
        let (ids, weights) = (&scratch.routes.ids, &scratch.routes.weights);
        let top = ids.len() / rows;
        let h = input.len() / rows;
        match self {
            Self::Resident(bank) if top == resident_width(top) => {
                // Split only across tokens. Grouping ranks changes rounding
                // relative to the rank-ordered reduction of paged experts.
                for start in (0..rows).step_by(bank.max_rows()) {
                    let end = (start + bank.max_rows()).min(rows);
                    bank.run(
                        &input[start * h..end * h],
                        &ids[start * top..end * top],
                        &weights[start * top..end * top],
                        &mut output[start * h..end * h],
                        end - start,
                    )?;
                }
                Ok(())
            }
            Self::Resident(bank) => {
                let group = resident_width(top);
                output.fill(0.);
                scratch.projected.resize(output.len(), 0.);
                scratch.ids.resize(rows * group, 0);
                scratch.weights.resize(rows * group, 0.);
                for start in (0..top).step_by(group) {
                    let width = (top - start).min(group);
                    scratch.weights.fill(0.);
                    for row in 0..rows {
                        let src = row * top + start;
                        let dst = row * group;
                        scratch.ids[dst..dst + width].copy_from_slice(&ids[src..src + width]);
                        scratch.weights[dst..dst + width]
                            .copy_from_slice(&weights[src..src + width]);
                    }
                    bank.run(
                        input,
                        &scratch.ids,
                        &scratch.weights,
                        &mut scratch.projected,
                        rows,
                    )?;
                    cpu.add(output, &scratch.projected);
                }
                Ok(())
            }
            Self::Projected(experts) => {
                scratch.assignments.resize_with(experts.len(), Vec::new);
                for assignments in &mut scratch.assignments {
                    assignments.clear();
                }
                for (at, (&id, &weight)) in ids.iter().zip(weights).enumerate() {
                    if weight > 0. {
                        scratch.assignments[id as usize].push((at / top, weight));
                    }
                }
                output.fill(0.);
                for (mlp, tokens) in experts
                    .iter()
                    .zip(&scratch.assignments)
                    .filter(|(_, t)| !t.is_empty())
                {
                    scratch.selected.clear();
                    for &(row, _) in tokens {
                        scratch
                            .selected
                            .extend_from_slice(&input[row * h..(row + 1) * h]);
                    }
                    let n = tokens.len() * mlp.width;
                    scratch.projected.resize(scratch.selected.len(), 0.);
                    scratch.gate_up.resize(2 * n, 0.);
                    scratch.middle.resize(n, 0.);
                    scratch
                        .scatter
                        .resize(tokens.len() * mlp.gate_up.scratch_width(), 0.);
                    mlp.gate_up.run(
                        &scratch.selected,
                        &mut scratch.gate_up,
                        tokens.len(),
                        &mut scratch.scatter,
                    )?;
                    cpu.swiglu(&scratch.gate_up, &mut scratch.middle, mlp.width);
                    mlp.down
                        .run(&scratch.middle, &mut scratch.projected, tokens.len())?;
                    for (&(row, weight), values) in
                        tokens.iter().zip(scratch.projected.chunks_exact(h))
                    {
                        for (out, &value) in output[row * h..(row + 1) * h].iter_mut().zip(values) {
                            *out += weight * value;
                        }
                    }
                }
                Ok(())
            }
            Self::Paged(_) => unreachable!("paged banks require a demand request"),
        }
    }
}

impl Routed {
    #[cfg(all(test, feature = "model-minicpmv47"))]
    pub(super) fn export(&self, expert: usize) -> Result<Vec<u8>> {
        match &self.experts {
            Bank::Resident(m) => m.export(expert),
            _ => anyhow::bail!("paged bank is not fully resident"),
        }
    }
    pub(super) fn statistics(&self) -> serde_json::Value {
        let mut stats = match &self.experts {
            Bank::Resident(_) | Bank::Projected(_) => serde_json::json!({}),
            Bank::Paged(p) => p.stats(),
        };
        stats["pruning"] = serde_json::json!({"minimum_weight":self.min_weight,
            "all":self.pruning,"decode":self.pruning_decode});
        stats
    }
    pub(super) fn load(
        backend: &Backend,
        loader: &Arc<QuantLoader>,
        cpu: &Cpu,
        c: &Config,
        p: &str,
        index: usize,
        storage: Storage<'_>,
    ) -> Result<Self> {
        let Storage {
            options,
            store,
            paging,
            grouped,
        } = storage;
        pruning::validate(options.experts.min_weight)?;
        let (m, record) = c.routed_layer(index).expect("routed layer configuration");
        let h = c.hidden_size;
        let f = m.intermediate;
        let top = resident_width(m.top_k);
        let name = format!("{p}.mlp.experts");
        let experts = if let Some(paging) = paging {
            Bank::Paged(Box::new(Paged::new(
                backend,
                store.unwrap(),
                record,
                paging,
            )?))
        } else if let Some(store) = store {
            let mut bank = backend.moe_packed(h, f, m.experts, top)?;
            for expert in 0..m.experts {
                bank.import(expert, store.read(record, expert)?.as_bytes())?;
            }
            Bank::Resident(bank)
        } else if grouped {
            let mut gate = Vec::with_capacity(m.experts);
            let mut down = Vec::with_capacity(m.experts);
            for expert in 0..m.experts {
                let (g, d) = cpu.pool.install(|| loader.expert(&name, expert, h, f))?;
                gate.push(g);
                down.push(d);
            }
            let experts = backend.load_moe_full_k(&gate, &down, top)?;
            drop((gate, down));
            loader.store.release_pages()?;
            Bank::Resident(experts)
        } else {
            Bank::Projected(
                (0..m.experts)
                    .map(|id| Mlp::load(backend, loader, cpu, &format!("{name}.{id}"), h, f))
                    .collect::<Result<_>>()?,
            )
        };
        let prediction = if paging.is_some()
            && options.experts.prefetch
            && let Some((next, next_record)) = c.routed_layer(index + 1)
        {
            let name = format!("{}.layers.{}", c.text_prefix, index + 1);
            Some((Router::load(loader, &name, h, next)?, next_record))
        } else {
            None
        };
        let shared_gate = if m.shared_gate {
            let gate = loader
                .store
                .get(&format!("{p}.mlp.shared_expert_gate.weight"))?;
            gate.require_shape(&[1, h], "shared expert gate")?;
            ensure!(gate.floating(), "shared expert gate must be floating");
            Some(gate)
        } else {
            None
        };
        Ok(Self {
            router: Router::load(loader, p, h, m)?,
            shared_gate,
            experts,
            prediction,
            shared: Mlp::load(
                backend,
                loader,
                cpu,
                &format!("{p}.mlp.{}", m.layout.shared_name()),
                h,
                m.shared_intermediate,
            )?,
            h,
            top: m.top_k,
            min_weight: options.experts.min_weight,
            pruning: pruning::Stats::default(),
            pruning_decode: pruning::Stats::default(),
        })
    }

    pub(super) fn forward(
        &mut self,
        w: &mut Buffers,
        e: &Execution<'_>,
        timings: &mut Timings,
        paging: Option<&Paging>,
    ) -> Result<()> {
        self.routed(
            (
                &w.normalized[..e.rows * self.h],
                &mut w.projected[..e.rows * self.h],
            ),
            &mut w.moe,
            e,
            timings,
            paging,
        )?;
        self.shared(w, e, timings)
    }

    pub(super) fn routed(
        &mut self,
        (input, output): (&[f32], &mut [f32]),
        scratch: &mut Scratch,
        e: &Execution<'_>,
        timings: &mut Timings,
        paging: Option<&Paging>,
    ) -> Result<()> {
        let rows = e.rows;
        timings.context(e.position, rows, e.index, e.verify);
        timings.stage(Phase::Cpu, "target router", || {
            self.router.run(e.cpu, input, &mut scratch.routes);
        });
        let ids = &scratch.routes.ids;
        let weights = &mut scratch.routes.weights;
        if self.min_weight > 0. {
            scratch.original.clear();
            scratch.original.extend_from_slice(weights);
            for row in weights.chunks_exact_mut(self.top) {
                pruning::apply(row, self.min_weight);
            }
            self.pruning.record(&scratch.original, weights, rows);
            if rows <= DECODE_BATCH_MAX_ROWS {
                self.pruning_decode.record(&scratch.original, weights, rows);
            }
        } else {
            self.pruning.record_unpruned(weights.len(), rows);
            if rows <= DECODE_BATCH_MAX_ROWS {
                self.pruning_decode.record_unpruned(weights.len(), rows);
            }
        }
        let request = timings.stage(Phase::Cpu, "target demand bookkeeping", || -> Result<_> {
            Ok(match &self.experts {
                Bank::Paged(bank) => Some(bank.request(
                    paging.context("paged experts require the model paging context")?,
                    ids,
                    weights,
                    e.position,
                    rows,
                )),
                Bank::Resident(_) | Bank::Projected(_) => None,
            })
        })?;
        if rows <= DECODE_BATCH_MAX_ROWS
            && let (Some((router, next)), Some(paging)) = (&self.prediction, paging)
        {
            timings.stage(Phase::Cpu, "target LES router", || {
                router.run(e.cpu, input, &mut scratch.predicted);
                for row in scratch.predicted.weights.chunks_exact_mut(router.top) {
                    pruning::apply(row, self.min_weight);
                }
                scratch.ids.clear();
                scratch.ids.extend(
                    scratch
                        .predicted
                        .ids
                        .iter()
                        .zip(&scratch.predicted.weights)
                        .filter_map(|(&id, &weight)| (weight > 0.).then_some(id)),
                );
            });
            timings.stage(Phase::Cpu, "target LES enqueue", || {
                paging.predict(*next, &scratch.ids)
            });
        }
        if e.trace.enabled() {
            e.trace.save(
                e.position,
                e.index,
                "router_weights_original",
                if self.min_weight > 0. {
                    &scratch.original
                } else {
                    weights
                },
            )?;
            e.trace.save(
                e.position,
                e.index,
                "router_ids",
                &ids.iter().map(|&i| i as f32).collect::<Vec<_>>(),
            )?;
            e.trace
                .save(e.position, e.index, "router_weights", weights)?;
        }
        timings.stage(Phase::Linear, "target routed", || match &mut self.experts {
            Bank::Paged(bank) => bank.run(
                paging.context("paged experts require the model paging context")?,
                input,
                (&scratch.routes.ids, &scratch.routes.weights),
                output,
                request.expect("paged expert demand"),
            ),
            bank => bank.execute(e.cpu, input, output, rows, scratch),
        })?;
        Ok(())
    }

    pub(super) fn shared(
        &self,
        w: &mut Buffers,
        e: &Execution<'_>,
        timings: &mut Timings,
    ) -> Result<()> {
        let rows = e.rows;
        timings.context(e.position, rows, e.index, e.verify);
        let f = self.shared.width;
        timings.stage(Phase::Linear, "target shared gateup", || {
            self.shared.gate_up.run(
                &w.normalized[..rows * self.h],
                &mut w.gate_up[..rows * 2 * f],
                rows,
                &mut w.scatter,
            )
        })?;
        timings.trace("target shared activation", || {
            e.cpu
                .swiglu(&w.gate_up[..rows * 2 * f], &mut w.middle[..rows * f], f);
        });
        timings.stage(Phase::Linear, "target shared down", || {
            self.shared.down.run(
                &w.middle[..rows * f],
                &mut w.attended[..rows * self.h],
                rows,
            )
        })?;
        timings.stage(Phase::Cpu, "target shared gate merge", || {
            let Some(shared_gate) = &self.shared_gate else {
                e.cpu.add(
                    &mut w.projected[..rows * self.h],
                    &w.attended[..rows * self.h],
                );
                return;
            };
            let mut gate = [0.];
            for row in 0..rows {
                e.cpu.dense_head(
                    shared_gate,
                    &w.normalized[row * self.h..(row + 1) * self.h],
                    &mut gate,
                );
                let scale = 1. / (1. + (-gate[0]).exp());
                for col in 0..self.h {
                    w.projected[row * self.h + col] += scale * w.attended[row * self.h + col];
                }
            }
        });
        Ok(())
    }
}
