use std::cell::RefCell;
use std::hash::{BuildHasherDefault, Hasher};

use hashbrown::HashMap;

pub(crate) const INLINE_KEY_CAP: usize = 24;
pub(crate) const INLINE_VAL_CAP: usize = 8;
pub(crate) const TLS_CACHE_LIMIT: usize = 32_768;

/// Fast 1-multiply FxHash for 3x u64 inline keys and u64 pair keys.
#[derive(Default)]
pub(crate) struct FastU64Hasher(u64);

impl Hasher for FastU64Hasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ (b as u64)).wrapping_mul(0x517C_C1B7_2722_0A95);
        }
    }
    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
}

pub(crate) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastU64Hasher>>;

/// 24-byte piece packed into 3 `u64` words + `len` for 3-instruction compare and hash.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct InlinePieceKey {
    pub w0: u64,
    pub w1: u64,
    pub w2: u64,
    pub len: u8,
}

impl std::hash::Hash for InlinePieceKey {
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.w0 ^ ((self.len as u64) << 56));
        if self.len > 8 {
            state.write_u64(self.w1);
        }
        if self.len > 16 {
            state.write_u64(self.w2);
        }
    }
}

impl InlinePieceKey {
    #[inline(always)]
    pub fn from_slice(piece: &[u8]) -> Self {
        let mut buf = [0u8; 24];
        buf[..piece.len()].copy_from_slice(piece);
        Self {
            w0: u64::from_ne_bytes(buf[0..8].try_into().unwrap()),
            w1: u64::from_ne_bytes(buf[8..16].try_into().unwrap()),
            w2: u64::from_ne_bytes(buf[16..24].try_into().unwrap()),
            len: piece.len() as u8,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct InlineTokenVal {
    pub len: u8,
    pub ids: [u32; INLINE_VAL_CAP],
}

pub(crate) struct TlsBpeScratch {
    pub tok_id: u64,
    pub cache: FastMap<InlinePieceKey, InlineTokenVal>,
    pub work: Vec<u32>,
}

impl TlsBpeScratch {
    fn new() -> Self {
        Self {
            tok_id: 0,
            cache: FastMap::with_capacity_and_hasher(4096, Default::default()),
            work: Vec::with_capacity(128),
        }
    }
}

thread_local! {
    pub(crate) static TLS_BPE: RefCell<TlsBpeScratch> = RefCell::new(TlsBpeScratch::new());
}

#[inline]
pub(crate) fn cache_insert(
    cache: &mut FastMap<InlinePieceKey, InlineTokenVal>,
    key: InlinePieceKey,
    slice: &[u32],
) {
    if cache.len() >= TLS_CACHE_LIMIT {
        cache.clear();
    }
    let mut ids = [0u32; INLINE_VAL_CAP];
    ids[..slice.len()].copy_from_slice(slice);
    cache.insert(key, InlineTokenVal { len: slice.len() as u8, ids });
}

pub(crate) fn merge_chunks(chunks: Vec<(Vec<u32>, Vec<u32>)>, n_docs: usize) -> (Vec<u32>, Vec<u64>) {
    let total_toks: usize = chunks.iter().map(|(ids, _)| ids.len()).sum();
    let mut flat = Vec::with_capacity(total_toks);
    let mut offsets = Vec::with_capacity(n_docs + 1);
    offsets.push(0u64);
    for (ids, lens) in chunks {
        flat.extend_from_slice(&ids);
        let mut cur = *offsets.last().unwrap();
        for l in lens {
            cur += l as u64;
            offsets.push(cur);
        }
    }
    (flat, offsets)
}
