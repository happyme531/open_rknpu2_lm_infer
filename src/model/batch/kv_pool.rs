//! One logical block owns one device page per full-attention layer.
use crate::npu::AttentionPage;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Weak};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct BlockHash(pub [u8; 32]);

/// Incremental page digest shared by admission and publication. An active
/// sequence only retains this fixed-size state for its writable page.
pub(super) struct PageHasher(Sha256);

impl PageHasher {
    pub(super) fn new(parent: Option<BlockHash>, page_size: usize) -> Self {
        let mut digest = Sha256::new();
        digest.update(parent.map_or([0; 32], |h| h.0));
        digest.update((page_size as u64).to_le_bytes());
        Self(digest)
    }

    pub(super) fn append(
        &mut self,
        token: u32,
        position: [usize; 3],
        image: Option<([u8; 32], usize)>,
    ) {
        self.0.update(token.to_le_bytes());
        for p in position {
            self.0.update((p as u64).to_le_bytes());
        }
        if let Some((image, offset)) = image {
            self.0.update([1]);
            self.0.update(image);
            self.0.update((offset as u64).to_le_bytes());
        } else {
            self.0.update([0]);
        }
    }

    pub(super) fn finish(&mut self) -> BlockHash {
        BlockHash(self.0.finalize_reset().into())
    }
}

pub(in crate::model) type BlockId = usize;
pub(in crate::model) type CheckpointPages = Vec<Weak<BlockId>>;

enum PageIndex {
    Content(BlockHash),
    // A new allocation gets a new identity, even when it reuses the same ID.
    Checkpoint(Arc<BlockId>),
}

#[derive(Default)]
enum BlockState {
    #[default]
    Free,
    Private,
    Sealed(PageIndex, Vec<AttentionPage>),
}

#[derive(Default)]
struct Block {
    refs: usize,
    state: BlockState,
}

pub(in crate::model) struct KvBlockManager {
    blocks: Vec<Block>,
    by_hash: HashMap<BlockHash, BlockId>,
    free: VecDeque<BlockId>,
    hits: u64,
    misses: u64,
    sealed: u64,
    evictions: u64,
    pub(super) sealed_metadata_bytes: u64,
}

impl KvBlockManager {
    pub(super) fn new(count: usize) -> Self {
        Self {
            blocks: (0..count).map(|_| Block::default()).collect(),
            by_hash: HashMap::new(),
            free: (0..count).collect(),
            hits: 0,
            misses: 0,
            sealed: 0,
            evictions: 0,
            sealed_metadata_bytes: 0,
        }
    }

    pub(super) fn free_blocks(&self) -> usize {
        self.free.len()
    }

    pub(super) fn lookup(&self, hashes: &[BlockHash]) -> Vec<BlockId> {
        hashes
            .iter()
            .map_while(|h| self.by_hash.get(h).copied())
            .collect()
    }

    pub(super) fn admission(&self, hits: &[BlockId], input_pages: usize) -> super::AdmitPreview {
        let dormant = hits.iter().filter(|&&id| self.blocks[id].refs == 0).count();
        super::AdmitPreview::new(hits.len(), dormant, input_pages)
    }

    pub(super) fn activate(&mut self, hits: &[BlockId]) {
        for &id in hits {
            self.blocks[id].refs += 1;
        }
        // Remove all newly active hits in one pass, preserving relative LRU order.
        if !hits.is_empty() {
            self.free.retain(|&id| self.blocks[id].refs == 0);
        }
    }

    pub(super) fn record_admit(&mut self, hit: bool) {
        if hit {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
    }

    pub(super) fn allocate_private(&mut self) -> BlockId {
        let id = self.free.pop_front().expect("checked free block count");
        let block = &mut self.blocks[id];
        if let BlockState::Sealed(index, pages) =
            std::mem::replace(&mut block.state, BlockState::Private)
        {
            if let PageIndex::Content(hash) = index {
                self.by_hash.remove(&hash);
            }
            self.sealed_metadata_bytes -= pages.iter().map(|p| p.metadata_bytes).sum::<u64>();
            drop(pages);
            self.evictions += 1;
        }
        block.refs = 1;
        id
    }

    pub(super) fn pages(&self, id: BlockId) -> &[AttentionPage] {
        let BlockState::Sealed(_, pages) = &self.blocks[id].state else {
            unreachable!("only indexed blocks can be attached")
        };
        pages
    }

    pub(super) fn publish(
        &mut self,
        id: BlockId,
        hash: BlockHash,
        seal: impl FnOnce() -> anyhow::Result<Vec<AttentionPage>>,
    ) -> anyhow::Result<()> {
        if !self.by_hash.contains_key(&hash) {
            self.seal(id, PageIndex::Content(hash), seal()?);
            self.by_hash.insert(hash, id);
        }
        Ok(())
    }

    fn seal(&mut self, id: BlockId, index: PageIndex, pages: Vec<AttentionPage>) {
        self.sealed_metadata_bytes += pages.iter().map(|p| p.metadata_bytes).sum::<u64>();
        self.blocks[id].state = BlockState::Sealed(index, pages);
        self.sealed += 1;
    }

    /// Bind recurrent state to the exact device pages of its execution slot.
    /// Weak identities let KV eviction invalidate a snapshot without pinning the pool.
    pub(super) fn bind_checkpoint(
        &mut self,
        table: &[BlockId],
        mut seal: impl FnMut(usize) -> anyhow::Result<Vec<AttentionPage>>,
    ) -> anyhow::Result<CheckpointPages> {
        // Publish the table only after every new handle is available. A
        // failed seal drops the temporary handles and leaves private pages
        // private, without disturbing pages bound by an older checkpoint.
        let mut pending = Vec::new();
        for (page, &id) in table.iter().enumerate() {
            if matches!(self.blocks[id].state, BlockState::Private) {
                pending.push((id, seal(page)?));
            }
        }
        for (id, pages) in pending {
            self.seal(id, PageIndex::Checkpoint(Arc::new(id)), pages);
        }
        Ok(table
            .iter()
            .map(|&id| {
                let BlockState::Sealed(PageIndex::Checkpoint(tag), _) = &self.blocks[id].state
                else {
                    unreachable!("checkpoint must own a full page")
                };
                Arc::downgrade(tag)
            })
            .collect())
    }

    pub(super) fn release(&mut self, ids: &[BlockId]) {
        // Within a simultaneous release, evict the deepest suffix first.
        for &id in ids.iter().rev() {
            let block = &mut self.blocks[id];
            block.refs -= 1;
            if block.refs == 0 {
                match block.state {
                    BlockState::Private => {
                        block.state = BlockState::Free;
                        self.free.push_front(id);
                    }
                    BlockState::Sealed(..) => self.free.push_back(id),
                    BlockState::Free => unreachable!("free block in an active table"),
                }
            }
        }
    }

    pub(super) fn stats(&self, tile: usize) -> Value {
        let cached = self
            .free
            .iter()
            .filter(|&&id| matches!(self.blocks[id].state, BlockState::Sealed(..)))
            .count();
        json!({"kv_pool_tokens": self.blocks.len() * tile, "page_size": tile,
               "total_blocks": self.blocks.len(), "free_blocks": self.free.len(),
               "active_blocks": self.blocks.len() - self.free.len(), "cached_blocks": cached,
               "hits": self.hits, "misses": self.misses, "blocks_sealed": self.sealed,
               "block_evictions": self.evictions, "sealed_metadata_bytes": self.sealed_metadata_bytes})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    use crate::input::RowIdentity;

    fn hash_page(parent: Option<BlockHash>, rows: &[RowIdentity]) -> BlockHash {
        let mut digest = PageHasher::new(parent, rows.len());
        for row in rows {
            digest.append(row.token, row.position, row.image);
        }
        digest.finish()
    }

    fn row(token: u32, pos: usize) -> RowIdentity {
        RowIdentity {
            token,
            position: [pos; 3],
            image: None,
        }
    }

    #[test]
    fn chain_and_row_identity() {
        let first = hash_page(None, &[row(8, 0)]);
        let second = hash_page(Some(first), &[row(9, 1)]);
        assert_ne!(second, hash_page(None, &[row(9, 1)]));
        assert_ne!(second, hash_page(Some(first), &[row(9, 2)]));
        let image = RowIdentity {
            image: Some(([0; 32], 0)),
            ..row(9, 1)
        };
        assert_ne!(second, hash_page(Some(first), std::slice::from_ref(&image)));
        assert_ne!(
            hash_page(None, std::slice::from_ref(&image)),
            hash_page(
                None,
                &[RowIdentity {
                    image: Some(([0; 32], 1)),
                    ..image.clone()
                }]
            )
        );
        let mut pool = KvBlockManager::new(2);
        let a = pool.allocate_private();
        pool.publish(a, first, || Ok(vec![])).unwrap();
        let b = pool.allocate_private();
        pool.publish(b, second, || Ok(vec![])).unwrap();
        assert_eq!(pool.lookup(&[first, second]), [a, b]);
        let fork = hash_page(Some(first), &[row(10, 1)]);
        assert_eq!(pool.lookup(&[first, fork]), [a]);
        assert!(pool.lookup(&[fork, second]).is_empty());
    }

    #[test]
    fn checkpoint_seal_failure_keeps_unpublished_blocks_private() -> Result<()> {
        let mut pool = KvBlockManager::new(3);
        let table: Vec<_> = (0..3).map(|_| pool.allocate_private()).collect();
        let existing = pool.bind_checkpoint(&table[..1], |_| Ok(vec![]))?;
        let error = pool
            .bind_checkpoint(&table, |page| match page {
                1 => Ok(vec![]),
                2 => Err(crate::npu::PageSealNoMemory.into()),
                _ => panic!("already bound page was sealed again"),
            })
            .unwrap_err();
        assert!(error.is::<crate::npu::PageSealNoMemory>());
        assert!(existing[0].upgrade().is_some());
        assert_eq!(pool.sealed, 1);
        assert!(
            table[1..]
                .iter()
                .all(|&id| matches!(pool.blocks[id].state, BlockState::Private))
        );
        pool.release(&table);
        assert_eq!(pool.stats(128)["cached_blocks"], 1);
        Ok(())
    }

    #[test]
    fn reclaiming_one_page_preserves_the_first_two_prefix_hits() -> anyhow::Result<()> {
        let mut pool = KvBlockManager::new(3);
        let hashes = [1, 2, 3].map(|i| BlockHash([i; 32]));
        let table: Vec<_> = hashes.iter().map(|_| pool.allocate_private()).collect();
        for (&id, hash) in table.iter().zip(hashes) {
            pool.publish(id, hash, || Ok(vec![]))?;
        }
        pool.release(&table);
        assert_eq!(pool.allocate_private(), table[2]);
        assert_eq!(pool.lookup(&hashes), table[..2]);
        Ok(())
    }

    #[test]
    fn full_input_fit_charges_only_incremental_pages() {
        use super::super::AdmitPreview;
        // Three hits, including one dormant page that admission must activate.
        for (end, expected) in [(512usize, 2), (513, 3)] {
            let p = AdmitPreview::new(3, 1, end.div_ceil(128));
            assert_eq!((p.immediate_blocks, p.required_blocks), (2, expected));
        }
        for (end, expected) in [(256usize, 2), (257, 3)] {
            let p = AdmitPreview::new(0, 0, end.div_ceil(128));
            assert_eq!((p.immediate_blocks, p.required_blocks), (1, expected));
        }
    }

    #[test]
    fn shared_hits_private_duplicates_and_lru() -> Result<()> {
        let hashes = [BlockHash([1; 32]), BlockHash([2; 32])];
        let mut pool = KvBlockManager::new(3);
        let a = pool.allocate_private();
        let duplicate = pool.allocate_private();
        pool.publish(a, hashes[0], || Ok(vec![]))?;
        pool.publish(duplicate, hashes[0], || {
            panic!("duplicate physical page must stay private")
        })?;
        let b = pool.allocate_private();
        pool.publish(b, hashes[1], || Ok(vec![]))?;
        pool.release(&[a, duplicate]);
        assert_eq!(pool.lookup(&hashes), [a, b]);
        assert_eq!(pool.admission(&[a, b], 3).immediate_blocks, 2);
        pool.activate(&[a, b]);
        assert_eq!(pool.allocate_private(), duplicate);
        assert_eq!(pool.free_blocks(), 0);
        assert_eq!(pool.admission(&[a, b], 3).immediate_blocks, 1);
        pool.release(&[b]); // held by the new shared request
        assert_eq!(pool.free_blocks(), 0);
        pool.release(&[a, b, duplicate]);
        assert_eq!(pool.allocate_private(), duplicate);
        assert_eq!(pool.allocate_private(), b);
        assert_eq!(pool.lookup(&hashes), [a]);
        assert!(pool.lookup(&[hashes[1]]).is_empty());
        assert_eq!(pool.stats(128)["block_evictions"], 1);
        Ok(())
    }
}
