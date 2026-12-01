//! KDA and convolution checkpoints; absorbed MLA KV remains resident.
use super::*;
use crate::{
    input::PreparedInput,
    model::{PreparedPrefill, batch::ssm_pool::SsmState},
};

pub(in crate::model) struct Checkpoint {
    position: usize,
    recurrent: Vec<mixer::Snapshot>,
}
pub(super) type PrefixCache = crate::model::prefix_cache::PrefixCache<Checkpoint>;

impl Checkpoint {
    fn restore_kda(&self, layers: &mut [Layer]) -> Result<()> {
        let mut buffers = self.recurrent.iter();
        for layer in layers {
            if let mixer::Mixer::Kda(k) = &mut layer.mixer {
                k.copy_from_checkpoint(buffers.next().unwrap())?;
            }
        }
        Ok(())
    }
}

impl SsmState for Ling3Tiny {
    type Checkpoint = Checkpoint;

    fn checkpoint_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| match &layer.mixer {
                mixer::Mixer::Kda(k) => k.checkpoint_bytes(),
                mixer::Mixer::Mla(_) => 0,
            })
            .sum()
    }

    fn new_checkpoint(&self) -> Result<Checkpoint> {
        Ok(Checkpoint {
            position: self.position,
            recurrent: self
                .layers
                .iter()
                .filter_map(|layer| layer.mixer.snapshot())
                .collect(),
        })
    }

    fn copy_into_checkpoint(&self, dst: &mut Checkpoint) -> Result<()> {
        let mut buffers = dst.recurrent.iter_mut();
        for layer in &self.layers {
            if let mixer::Mixer::Kda(k) = &layer.mixer {
                k.copy_into_checkpoint(buffers.next().unwrap())?;
            }
        }
        dst.position = self.position;
        Ok(())
    }

    fn copy_from_checkpoint(&mut self, src: &Checkpoint) -> Result<()> {
        src.restore_kda(&mut self.layers)?;
        self.position = src.position;
        self.last_hidden.clear();
        self.logits.clear();
        Ok(())
    }

    fn swap_checkpoint(&mut self, buf: &mut Checkpoint) -> Result<()> {
        let mut buffers = buf.recurrent.iter_mut();
        for layer in &mut self.layers {
            if let mixer::Mixer::Kda(k) = &mut layer.mixer {
                k.swap_checkpoint(buffers.next().unwrap());
            }
        }
        std::mem::swap(&mut self.position, &mut buf.position);
        self.last_hidden.clear();
        self.logits.clear();
        Ok(())
    }
}

impl Ling3Tiny {
    fn save_prefix_checkpoint(&mut self) -> Result<()> {
        if self.position == 0 || self.prefix_cache.settings.capacity == 0 {
            return Ok(());
        }
        if self.prefix_cache.reuse(self.position) {
            return Ok(());
        }
        let start = Instant::now();
        self.prefix_cache.make_room();
        let checkpoint = self.new_checkpoint()?;
        let bytes = checkpoint
            .recurrent
            .iter()
            .map(mixer::Snapshot::bytes)
            .sum();
        self.prefix_cache.insert(
            self.position,
            checkpoint,
            bytes,
            start.elapsed().as_secs_f64() * 1000.,
        );
        Ok(())
    }

    pub(super) fn restore_cached_prefix(&mut self, maximum: usize) -> Result<usize> {
        ensure!(maximum <= self.position, "cannot extend Ling prefix");
        if maximum == self.position {
            return Ok(maximum);
        }
        let Some(checkpoint) = self
            .prefix_cache
            .entries
            .iter()
            .rev()
            .find(|c| c.position <= maximum)
        else {
            return Ok(0);
        };
        let position = checkpoint.position;
        let result = (|| -> Result<()> {
            checkpoint.state.restore_kda(&mut self.layers)?;
            for layer in &mut self.layers {
                layer.mixer.truncate_mla(position)?;
            }
            self.position = position;
            self.last_hidden.clear();
            self.logits.clear();
            Ok(())
        })();
        if let Err(error) = result {
            self.reset()?;
            return Err(error);
        }
        // A new request may overwrite every discarded KV row.
        self.prefix_cache.entries.retain(|c| c.position <= position);
        self.prefix_cache.hits += 1;
        Ok(position)
    }

    pub(super) fn prepare_prompt<'a>(
        &mut self,
        input: &'a PreparedInput,
        start: usize,
    ) -> Result<PreparedPrefill<'a>> {
        input.validate()?;
        ensure!(input.images.is_empty(), "Ling does not support images");
        ensure!(
            start == self.position
                && start < input.tokens.len()
                && input.tokens.len() <= self.options.context,
            "invalid Ling prepared prompt"
        );
        let prepared = PreparedPrefill {
            input,
            start,
            steps: self.prefix_cache.plan(input, start, self.options.chunk),
            checkpoint: self.prefix_cache.last_position(),
            plan_id: Some(crate::model::prefill::PlanId::new()),
        };
        self.prepare_rows(
            start..input.tokens.len(),
            prepared.plan_id,
            prepared.steps.iter().map(|s| s.range.len()).collect(),
        )?;
        Ok(prepared)
    }

    pub(super) fn consume_prepared(
        &mut self,
        prepared: PreparedPrefill<'_>,
        cancel: &AtomicBool,
    ) -> Result<()> {
        let PreparedPrefill {
            input,
            start,
            steps,
            checkpoint,
            plan_id,
        } = prepared;
        ensure!(
            start == self.position
                && start < input.tokens.len()
                && checkpoint == self.prefix_cache.last_position()
                && steps.first().is_some_and(|s| s.range.start == start)
                && steps
                    .last()
                    .is_some_and(|s| s.range.end == input.tokens.len()),
            "Ling prepared prefill no longer matches the prefix cache"
        );
        self.check_input(&input.tokens[start..])?;
        self.workspaces
            .begin_prepared(start..input.tokens.len(), plan_id)?;
        let result = (|| -> Result<()> {
            self.reserve(input.tokens.len())?;
            self.prefix_cache.begin_request();
            for step in steps {
                ensure!(!cancel.load(Ordering::Relaxed), "generation cancelled");
                if step.checkpoint {
                    self.save_prefix_checkpoint()?;
                }
                self.chunk(&input.tokens[step.range], Some(cancel))?;
            }
            ensure!(!cancel.load(Ordering::Relaxed), "generation cancelled");
            self.output()?;
            Ok(())
        })();
        self.complete_input(result)
    }
}

#[cfg(test)]
mod tests;
