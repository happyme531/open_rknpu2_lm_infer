//! Gated DeltaNet state carried across a paged KV hit.
use super::{decoder::LayerSeqState, runtime::SeqState};
use crate::{layers::gated_delta::Snapshot, model::batch::ssm_pool::SsmState};
use anyhow::Result;

pub(in crate::model) struct RecurrentCheckpoint {
    layers: Vec<Snapshot>,
    position: usize,
    next_rope_position: usize,
}

impl SsmState for SeqState {
    type Checkpoint = RecurrentCheckpoint;

    fn checkpoint_bytes(&self) -> usize {
        self.mixers
            .iter()
            .map(|layer| match &*layer {
                LayerSeqState::Recurrent(s) => {
                    let mem = s.memory_usage();
                    mem.canonical_state_bytes + mem.convolution_history_bytes
                }
                LayerSeqState::Attention(_) => 0,
            })
            .sum()
    }

    fn new_checkpoint(&self) -> Result<Self::Checkpoint> {
        let layers = self
            .mixers
            .iter()
            .filter_map(|layer| match &*layer {
                LayerSeqState::Recurrent(s) => Some(s.snapshot()),
                LayerSeqState::Attention(_) => None,
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(RecurrentCheckpoint {
            layers,
            position: self.position,
            next_rope_position: self.next_rope_position,
        })
    }

    fn copy_into_checkpoint(&self, dst: &mut Self::Checkpoint) -> Result<()> {
        let mut buffers = dst.layers.iter_mut();
        for layer in self.mixers.iter() {
            if let LayerSeqState::Recurrent(s) = &*layer {
                s.copy_into_checkpoint(buffers.next().unwrap());
            }
        }
        dst.position = self.position;
        dst.next_rope_position = self.next_rope_position;
        Ok(())
    }

    fn copy_from_checkpoint(&mut self, src: &Self::Checkpoint) -> Result<()> {
        let mut buffers = src.layers.iter();
        for layer in self.mixers.iter_mut() {
            if let LayerSeqState::Recurrent(s) = layer {
                s.restore(buffers.next().unwrap())?;
            }
        }
        self.position = src.position;
        self.next_rope_position = src.next_rope_position;
        Ok(())
    }

    fn swap_checkpoint(&mut self, buf: &mut Self::Checkpoint) -> Result<()> {
        let mut buffers = buf.layers.iter_mut();
        for layer in self.mixers.iter_mut() {
            if let LayerSeqState::Recurrent(s) = layer {
                s.swap_checkpoint(buffers.next().unwrap());
            }
        }
        std::mem::swap(&mut self.position, &mut buf.position);
        std::mem::swap(&mut self.next_rope_position, &mut buf.next_rope_position);
        Ok(())
    }
}
