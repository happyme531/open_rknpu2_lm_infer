use super::*;
use anyhow::ensure;

impl Snapshot {
    pub fn bytes(&self) -> usize {
        self.state.allocated_bytes()
            + self
                .convolution
                .iter()
                .map(ConvState::allocated_bytes)
                .sum::<usize>()
    }
}

impl Kda {
    pub(in crate::model::ling3tiny) fn checkpoint_bytes(&self) -> usize {
        self.state.allocated_bytes()
            + self
                .conv
                .iter()
                .map(|c| c.state.allocated_bytes())
                .sum::<usize>()
    }

    pub(in crate::model::ling3tiny) fn copy_into_checkpoint(
        &self,
        dst: &mut Snapshot,
    ) -> Result<()> {
        dst.state.restore(&self.state)?;
        for (history, conv) in dst.convolution.iter_mut().zip(&self.conv) {
            history.restore(&conv.state)?;
        }
        Ok(())
    }

    pub(in crate::model::ling3tiny) fn copy_from_checkpoint(
        &mut self,
        src: &Snapshot,
    ) -> Result<()> {
        ensure!(
            self.conv.len() == src.convolution.len(),
            "KDA convolution checkpoint mismatch"
        );
        self.state.restore(&src.state)?;
        for (conv, history) in self.conv.iter_mut().zip(&src.convolution) {
            conv.state.restore(history)?;
        }
        Ok(())
    }

    pub(in crate::model::ling3tiny) fn swap_checkpoint(&mut self, buf: &mut Snapshot) {
        std::mem::swap(&mut self.state, &mut buf.state);
        for (conv, history) in self.conv.iter_mut().zip(&mut buf.convolution) {
            std::mem::swap(&mut conv.state, history);
        }
    }
}

impl Mixer {
    pub fn snapshot(&self) -> Option<Snapshot> {
        match self {
            Self::Kda(k) => Some(Snapshot {
                state: k.state.clone(),
                convolution: k.conv.iter().map(|c| c.state.clone()).collect(),
            }),
            Self::Mla(_) => None,
        }
    }

    pub fn truncate_mla(&mut self, position: usize) -> Result<()> {
        if let Self::Mla(m) = self {
            m.cache.truncate(position)?;
        }
        Ok(())
    }
}
