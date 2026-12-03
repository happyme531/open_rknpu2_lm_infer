use super::super::GenerationEvent;
use anyhow::{Result, ensure};
use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::{Notify, mpsc};

pub(super) const TIMEOUT: Duration = Duration::from_secs(30);
const MAX_BYTES: usize = 1024 * 1024;

pub(super) struct Outbox {
    tx: mpsc::Sender<GenerationEvent>,
    wait_for_capacity: mpsc::Sender<()>,
    cancel: Arc<AtomicBool>,
    events: VecDeque<GenerationEvent>,
    bytes: usize,
    blocked_since: Option<Instant>,
}

fn bytes(event: &GenerationEvent) -> usize {
    match event {
        GenerationEvent::Token(text) | GenerationEvent::Error(text) => text.len(),
        GenerationEvent::Finished(result) => result.text.len(),
    }
}

impl Outbox {
    pub fn new(
        downstream: mpsc::Sender<GenerationEvent>,
        cancel: Arc<AtomicBool>,
        wake: Arc<Notify>,
    ) -> Self {
        let (wait_for_capacity, mut blocked) = mpsc::channel(1);
        let tx = downstream.clone();
        let receiver_cancel = cancel.clone();
        tokio::spawn(async move {
            let mut waiting = false;
            loop {
                tokio::select! {
                    _ = downstream.closed() => break,
                    signal = blocked.recv() => {
                        if signal.is_none() { return; }
                        waiting = true;
                    }
                    permit = downstream.reserve(), if waiting => {
                        let Ok(permit) = permit else { break };
                        // The scheduler is the only sender. Let it use this capacity.
                        drop(permit);
                        waiting = false;
                        wake.notify_one();
                    }
                }
            }
            receiver_cancel.store(true, Ordering::Release);
            wake.notify_one();
        });
        Self {
            tx,
            wait_for_capacity,
            cancel,
            events: VecDeque::new(),
            bytes: 0,
            blocked_since: None,
        }
    }

    pub fn cancel_flag(&self) -> &AtomicBool {
        &self.cancel
    }

    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire) || self.tx.is_closed()
    }

    pub fn deadline(&self) -> Option<Instant> {
        self.blocked_since.map(|start| start + TIMEOUT)
    }

    pub fn blocked(&self) -> bool {
        !self.events.is_empty()
    }

    pub fn push(&mut self, event: GenerationEvent) -> Result<()> {
        let size = bytes(&event);
        ensure!(
            size <= MAX_BYTES - self.bytes,
            "generation output exceeded the outbox limit"
        );
        self.bytes += size;
        self.events.push_back(event);
        Ok(())
    }

    pub fn error(&mut self, message: String) {
        self.events.clear();
        self.bytes = 0;
        let _ = self.push(GenerationEvent::Error(message));
    }

    /// False indicates cancellation or an expired backpressure deadline.
    pub fn flush(&mut self, now: Instant) -> bool {
        if self.cancelled() || self.deadline().is_some_and(|deadline| now >= deadline) {
            return false;
        }
        while let Some(event) = self.events.pop_front() {
            let size = bytes(&event);
            match self.tx.try_send(event) {
                Ok(()) => {
                    self.bytes -= size;
                    self.blocked_since = None;
                }
                Err(mpsc::error::TrySendError::Full(event)) => {
                    self.events.push_front(event);
                    if self.blocked_since.is_none() {
                        self.blocked_since = Some(now);
                        let _ = self.wait_for_capacity.try_send(());
                    }
                    return true;
                }
                Err(mpsc::error::TrySendError::Closed(_)) => return false,
            }
        }
        self.blocked_since = None;
        true
    }
}
