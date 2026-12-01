//! Bounded storage and eviction for page-aligned recurrent checkpoints.
use super::{
    BlockHash,
    kv_pool::{BlockId, CheckpointPages, KvBlockManager},
    runtime::Checkpoints,
};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};

/// The model owns the layout, including any convolution histories and RoPE cursor.
/// All slots in one pool share this layout. Copy and swap reuse their storage.
/// The caller attaches or truncates attention KV at the corresponding boundary.
pub(in crate::model) trait SsmState {
    type Checkpoint;
    fn checkpoint_bytes(&self) -> usize;
    fn new_checkpoint(&self) -> Result<Self::Checkpoint>;
    fn copy_into_checkpoint(&self, dst: &mut Self::Checkpoint) -> Result<()>;
    fn copy_from_checkpoint(&mut self, src: &Self::Checkpoint) -> Result<()>;
    fn swap_checkpoint(&mut self, checkpoint: &mut Self::Checkpoint) -> Result<()>;
}

struct Entry<B> {
    buffer: B,
    pages: CheckpointPages,
    hash: Option<BlockHash>,
    shared: bool,
}

impl<B> Entry<B> {
    fn live(&self) -> bool {
        self.pages.iter().all(|page| page.strong_count() != 0)
    }
}

pub(in crate::model) struct SsmCheckpointPool<S: SsmState> {
    capacity: usize,
    slot_bytes: usize,
    entries: Vec<Entry<S::Checkpoint>>,
    by_hash: HashMap<BlockHash, usize>,
    lru: VecDeque<usize>,
    recent: VecDeque<Vec<BlockHash>>,
    copies: u64,
    swaps: u64,
    captures: u64,
    evictions: u64,
    skipped: u64,
}

impl<S: SsmState> SsmCheckpointPool<S> {
    pub(in crate::model) fn new(template: &S, capacity: usize) -> Result<Self> {
        let slot_bytes = template.checkpoint_bytes();
        slot_bytes
            .checked_mul(capacity)
            .context("SSM checkpoint capacity exceeds addressable memory")?;
        let mut entries = Vec::new();
        let mut by_hash = HashMap::new();
        let mut lru = VecDeque::new();
        entries.try_reserve_exact(capacity)?;
        by_hash.try_reserve(capacity)?;
        lru.try_reserve_exact(capacity)?;
        Ok(Self {
            capacity,
            slot_bytes,
            entries,
            by_hash,
            lru,
            recent: VecDeque::new(),
            copies: 0,
            swaps: 0,
            captures: 0,
            evictions: 0,
            skipped: 0,
        })
    }

    fn touch(&mut self, id: usize, empty: bool) {
        self.lru.retain(|&entry| entry != id);
        if empty {
            self.lru.push_front(id);
        } else {
            self.lru.push_back(id);
        }
    }

    fn reusable_slot(
        &self,
        ancestors: &[BlockHash],
        previous_decode: Option<BlockHash>,
    ) -> Option<usize> {
        if let Some(&id) = previous_decode
            .as_ref()
            .and_then(|hash| self.by_hash.get(hash))
            && !self.entries[id].shared
        {
            return Some(id);
        }
        let oldest = *self.lru.front()?;
        if self.entries[oldest].hash.is_none() {
            return Some(oldest);
        }
        if let Some(id) = self
            .lru
            .iter()
            .copied()
            .find(|&id| !self.entries[id].live())
        {
            return Some(id);
        }
        if self.entries.len() < self.capacity {
            return None;
        }
        self.lru
            .iter()
            .copied()
            .find(|&id| !self.entries[id].shared)
            .or_else(|| {
                self.lru
                    .iter()
                    .copied()
                    .find(|&id| !ancestors.contains(&self.entries[id].hash.unwrap()))
            })
    }
}

impl<S: SsmState> Checkpoints<S> for SsmCheckpointPool<S> {
    fn enabled(&self) -> bool {
        self.capacity > 0
    }

    fn lookup(&self, _: &KvBlockManager, hashes: &[BlockHash]) -> Vec<BlockId> {
        hashes
            .iter()
            .rev()
            .filter_map(|hash| self.by_hash.get(hash))
            .find_map(|&id| {
                self.entries[id]
                    .pages
                    .iter()
                    .map(|p| p.upgrade().map(|id| *id))
                    .collect::<Option<Vec<_>>>()
            })
            .unwrap_or_default()
    }

    fn begin(&mut self, hashes: &[BlockHash], hit_pages: usize) -> Option<usize> {
        if hashes.is_empty() || !self.enabled() {
            return None;
        }
        let branch = self
            .recent
            .iter()
            .map(|previous| {
                previous
                    .iter()
                    .zip(hashes)
                    .take_while(|(a, b)| a == b)
                    .count()
            })
            .max()
            .unwrap_or(0);
        // Keep only page identities. Repeated prompts occupy a single history entry.
        const HISTORY: usize = 64;
        if let Some(i) = self.recent.iter().position(|p| p == hashes) {
            let previous = self.recent.remove(i).unwrap();
            self.recent.push_back(previous);
        } else {
            if self.recent.len() == HISTORY {
                self.recent.pop_front();
            }
            self.recent.push_back(hashes.to_vec());
        }
        let hash = hashes.get(branch.checked_sub(1)?)?;
        if let Some(&id) = self.by_hash.get(hash)
            && self.entries[id].live()
        {
            self.entries[id].shared = true;
            None
        } else {
            (branch > hit_pages).then_some(branch)
        }
    }

    fn restore(&mut self, state: &mut S, hash: BlockHash) -> Result<()> {
        let id = *self
            .by_hash
            .get(&hash)
            .context("missing recurrent checkpoint")?;
        let entry = &mut self.entries[id];
        let shared = entry.shared;
        if shared {
            state.copy_from_checkpoint(&entry.buffer)?;
            self.copies += 1;
        } else {
            let result = state.swap_checkpoint(&mut entry.buffer);
            self.by_hash.remove(&hash);
            entry.hash = None;
            entry.pages.clear();
            self.touch(id, true);
            result?;
            self.swaps += 1;
            return Ok(());
        }
        self.touch(id, false);
        Ok(())
    }

    fn capture(
        &mut self,
        state: &S,
        path: &[BlockHash],
        shared: bool,
        previous_decode: Option<BlockHash>,
        bind: impl FnOnce() -> Result<CheckpointPages>,
    ) -> Result<()> {
        let (&hash, ancestors) = path.split_last().context("missing checkpoint page")?;
        let existing = self.by_hash.get(&hash).copied();
        if let Some(id) = existing
            && self.entries[id].live()
        {
            self.entries[id].shared |= shared;
            self.touch(id, false);
            return Ok(());
        }
        let reuse = existing.or_else(|| self.reusable_slot(ancestors, previous_decode));
        if reuse.is_none() && self.entries.len() == self.capacity {
            self.skipped += 1;
            return Ok(());
        }
        let pages = bind()?;
        let id = if let Some(id) = reuse {
            let entry = &mut self.entries[id];
            if let Some(old_hash) = entry.hash.take() {
                self.by_hash.remove(&old_hash);
                self.evictions += 1;
            }
            if let Err(error) = state.copy_into_checkpoint(&mut entry.buffer) {
                self.touch(id, true);
                return Err(error);
            }
            id
        } else {
            let buffer = state.new_checkpoint()?;
            let id = self.entries.len();
            self.entries.push(Entry {
                buffer,
                pages: vec![],
                hash: None,
                shared: false,
            });
            id
        };
        self.entries[id].pages = pages;
        self.entries[id].hash = Some(hash);
        self.entries[id].shared = shared;
        self.by_hash.insert(hash, id);
        self.touch(id, false);
        self.captures += 1;
        Ok(())
    }

    fn stats(&self) -> Option<Value> {
        Some(json!({
            "total_slots": self.capacity, "allocated_slots": self.entries.len(), "slot_bytes": self.slot_bytes,
            "allocated_bytes": self.entries.len() * self.slot_bytes, "capacity_bytes": self.capacity * self.slot_bytes, "cached_slots": self.by_hash.values().filter(|&&id| self.entries[id].live()).count(),
            "hits": self.copies + self.swaps, "zero_copy_hits": self.swaps, "copy_hits": self.copies,
            "captures": self.captures, "evictions": self.evictions, "capture_skipped_budget": self.skipped,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct State {
        values: Vec<f32>,
        allocations: std::cell::Cell<usize>,
        copies_into: std::cell::Cell<usize>,
        fail_new: bool,
    }
    impl SsmState for State {
        type Checkpoint = Vec<f32>;
        fn checkpoint_bytes(&self) -> usize {
            self.values.len() * size_of::<f32>()
        }
        fn new_checkpoint(&self) -> Result<Vec<f32>> {
            anyhow::ensure!(!self.fail_new, "allocation failed");
            self.allocations.set(self.allocations.get() + 1);
            Ok(self.values.clone())
        }
        fn copy_into_checkpoint(&self, buf: &mut Vec<f32>) -> Result<()> {
            self.copies_into.set(self.copies_into.get() + 1);
            buf.copy_from_slice(&self.values);
            Ok(())
        }
        fn copy_from_checkpoint(&mut self, buf: &Self::Checkpoint) -> Result<()> {
            self.values.copy_from_slice(buf);
            Ok(())
        }
        fn swap_checkpoint(&mut self, buf: &mut Vec<f32>) -> Result<()> {
            std::mem::swap(&mut self.values, buf);
            Ok(())
        }
    }

    #[test]
    fn capture_grows_lazily_after_reusing_free_or_previous_decode_slots() -> Result<()> {
        let mut state = State {
            values: vec![1., 2.],
            fail_new: true,
            ..Default::default()
        };
        let mut pool = SsmCheckpointPool::new(&state, 3)?;
        let [a, b, c, d, e, f] = [1, 2, 3, 4, 5, 6].map(|n| BlockHash([n; 32]));
        let initial = pool.stats().unwrap();
        assert_eq!(initial["allocated_bytes"], 0);
        assert_eq!(initial["capacity_bytes"], 24);
        assert!(
            pool.capture(&state, &[a], false, None, || Ok(vec![]))
                .is_err()
        );
        assert!(pool.entries.is_empty() && pool.by_hash.is_empty() && pool.lru.is_empty());

        state.fail_new = false;
        pool.capture(&state, &[a], false, None, || Ok(vec![]))?;
        assert_eq!((state.allocations.get(), state.copies_into.get()), (1, 0));
        pool.capture(&state, &[a, b], false, Some(a), || Ok(vec![]))?;
        assert_eq!((state.allocations.get(), state.copies_into.get()), (1, 1));
        pool.restore(&mut state, b)?;
        pool.capture(&state, &[c], true, None, || Ok(vec![]))?;
        assert_eq!((state.allocations.get(), state.copies_into.get()), (1, 2));
        pool.capture(&state, &[d], false, None, || Ok(vec![]))?;
        pool.capture(&state, &[e], false, None, || Ok(vec![]))?;
        pool.capture(&state, &[f], false, None, || Ok(vec![]))?;
        assert_eq!(state.allocations.get(), 3);
        assert!(pool.by_hash.contains_key(&c)); // oldest but shared
        assert!(!pool.by_hash.contains_key(&d)); // oldest private entry
        assert!(pool.by_hash.contains_key(&e));
        assert_eq!(pool.stats().unwrap()["allocated_bytes"], 24);
        Ok(())
    }

    #[test]
    fn recycled_block_number_never_revives_an_unrelated_checkpoint() -> Result<()> {
        let mut kv = KvBlockManager::new(2);
        let mut state = State {
            values: vec![1.],
            ..Default::default()
        };
        let mut pool = SsmCheckpointPool::new(&state, 2)?;
        let [a, b] = [1, 2].map(|n| BlockHash([n; 32]));
        let root = kv.allocate_private();
        let leaf = kv.allocate_private();
        pool.capture(&state, &[a], true, None, || {
            kv.bind_checkpoint(&[root], |_| Ok(vec![]))
        })?;
        pool.capture(&state, &[a, b], true, None, || {
            kv.bind_checkpoint(&[root, leaf], |_| Ok(vec![]))
        })?;
        kv.release(&[root, leaf]);
        assert_eq!(pool.lookup(&kv, &[a, b]), [root, leaf]);
        let replacement = kv.allocate_private();
        assert_eq!(replacement, leaf);
        assert_eq!(pool.lookup(&kv, &[a, b]), [root]);
        kv.activate(&[root]);
        state.values[0] = 2.;
        pool.capture(&state, &[a, b], true, None, || {
            kv.bind_checkpoint(&[root, replacement], |_| Ok(vec![]))
        })?;
        state.values[0] = 0.;
        pool.restore(&mut state, b)?;
        assert_eq!(state.values, [2.]);
        assert_eq!(pool.lookup(&kv, &[a, b]), [root, replacement]);
        Ok(())
    }

    #[test]
    fn full_budget_exclusive_restore_and_shared_ancestors() -> Result<()> {
        let mut state = State {
            values: vec![1., 2.],
            ..Default::default()
        };
        let mut pool = SsmCheckpointPool::new(&state, 2)?;
        assert_eq!(pool.entries.len(), 0);
        let [a, b, c, d] = [1, 2, 3, 4].map(|n| BlockHash([n; 32]));
        pool.capture(&state, &[a], false, None, || Ok(vec![]))?;
        let stored = pool.entries[0].buffer.as_ptr();
        state.values.fill(0.);
        pool.restore(&mut state, a)?;
        assert_eq!(state.values.as_ptr(), stored);
        assert_eq!(state.values, [1., 2.]);
        assert!(!pool.by_hash.contains_key(&a));

        assert_eq!(pool.begin(&[a, b], 0), None);
        assert_eq!(pool.begin(&[a, c], 0), Some(1));
        pool.capture(&state, &[a], false, None, || Ok(vec![]))?;
        pool.begin(&[a, d], 1); // promote existing tail to a shared branch
        for _ in 0..2 {
            state.values.fill(0.);
            pool.restore(&mut state, a)?;
            assert_eq!(state.values.as_ptr(), stored);
            assert_eq!(state.values, [1., 2.]);
        }
        pool.capture(&state, &[a, b], false, None, || Ok(vec![]))?;
        pool.capture(&state, &[a, c], false, Some(b), || Ok(vec![]))?;
        assert!(!pool.by_hash.contains_key(&b));
        assert!(pool.by_hash.contains_key(&c));
        pool.capture(&state, &[a, c], true, None, || Ok(vec![]))?;
        pool.capture(&state, &[a, c, d], false, Some(c), || Ok(vec![]))?;
        assert_eq!(
            (pool.swaps, pool.copies, pool.evictions, pool.skipped),
            (1, 2, 1, 1)
        );

        let mut empty = SsmCheckpointPool::new(&state, 0)?;
        assert!(!empty.enabled());
        assert_eq!(empty.begin(&[a], 0), None);
        empty.capture(&state, &[a], false, None, || Ok(vec![]))?;
        assert!(!empty.by_hash.contains_key(&a));
        Ok(())
    }
}
