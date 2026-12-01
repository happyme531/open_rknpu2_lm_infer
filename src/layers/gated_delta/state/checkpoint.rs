use super::*;

/// Committed recurrent state and causal convolution history at one boundary.
pub struct Snapshot {
    dim: GdnDimensions,
    kernel: usize,
    state: Vec<f32>,
    conv: ConvState,
    position: usize,
}

impl Snapshot {
    pub fn bytes(&self) -> usize {
        self.state.len() * 4 + self.conv.allocated_bytes()
    }
}

impl LayerState {
    pub fn snapshot(&self) -> Result<Snapshot> {
        ensure!(
            self.pending.is_none(),
            "cannot snapshot tentative GDN state"
        );
        Ok(Snapshot {
            dim: self.dim,
            kernel: self.kernel,
            state: self.state.clone(),
            conv: self.conv.clone(),
            position: self.position,
        })
    }

    pub fn restore(&mut self, snapshot: &Snapshot) -> Result<()> {
        ensure!(
            self.pending.is_none(),
            "GDN verification transaction is active"
        );
        ensure!(
            self.dim == snapshot.dim && self.kernel == snapshot.kernel,
            "GDN snapshot shape mismatch"
        );
        self.state.clone_from(&snapshot.state);
        self.conv.restore(&snapshot.conv)?;
        self.position = snapshot.position;
        Ok(())
    }
}

#[cfg(any(feature = "model-qwen35", feature = "model-minicpmv47"))]
impl LayerState {
    pub(crate) fn swap_checkpoint(&mut self, buf: &mut Snapshot) {
        debug_assert!(self.pending.is_none());
        std::mem::swap(&mut self.state, &mut buf.state);
        std::mem::swap(&mut self.conv, &mut buf.conv);
        std::mem::swap(&mut self.position, &mut buf.position);
    }

    pub(crate) fn copy_into_checkpoint(&self, buf: &mut Snapshot) {
        debug_assert!(self.pending.is_none());
        buf.state.copy_from_slice(&self.state);
        buf.conv.clone_from(&self.conv);
        buf.position = self.position;
    }
}

#[cfg(all(test, any(feature = "model-qwen35", feature = "model-minicpmv47")))]
#[test]
fn pooled_gdn_restores_both_buffers_and_position() -> Result<()> {
    let dim = GdnDimensions::new(1, 1, 2, 2)?;
    let mut layer = LayerState::new(dim, 3, 1)?;
    layer.state.fill(5.);
    layer.conv.append(&vec![3.; dim.conv_width() * 2])?;
    layer.position = 128;
    let mut buffer = layer.snapshot()?;
    let stored = (buffer.state.as_ptr(), buffer.conv.history().as_ptr());
    let original = (layer.state.as_ptr(), layer.conv.history().as_ptr());
    layer.reset();
    layer.restore(&buffer)?;
    assert_eq!(
        (layer.state.as_ptr(), layer.conv.history().as_ptr()),
        original
    );
    assert!(layer.state.iter().all(|&v| v == 5.));
    layer.state.fill(7.);
    layer.copy_into_checkpoint(&mut buffer);
    layer.reset();
    layer.swap_checkpoint(&mut buffer);
    assert_eq!(
        (layer.state.as_ptr(), layer.conv.history().as_ptr()),
        stored
    );
    assert_eq!(layer.position, 128);
    assert!(layer.state.iter().all(|&v| v == 7.));
    assert!(layer.conv.history().iter().all(|&v| v == 3.));
    Ok(())
}
