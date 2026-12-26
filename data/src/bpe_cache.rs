use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::hash::{BuildHasherDefault, Hasher};

use hashbrown::HashMap;

use crate::bpe_norm::NormalizerMode;
use crate::bpe_pretok::PreTokenizerMode;

/// Optional configuration controlling normalization, byte fallback, and BOS/EOS handling.
#[derive(Clone, Copy, Debug)]
pub struct TokenizerConfig {
    pub pretokenizer: PreTokenizerMode,
    pub normalizer: NormalizerMode,
    pub lowercase: bool,
    pub add_prefix_space: bool,
    pub byte_fallback: bool,
    pub split_digits: bool,
    pub split_punctuation: bool,
    pub unk_id: Option<u32>,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
}

impl Default for TokenizerConfig {
    fn default() -> Self {
        Self {
            pretokenizer: PreTokenizerMode::ByteLevel,
            normalizer: NormalizerMode::None,
            lowercase: false,
            add_prefix_space: false,
            byte_fallback: true,
            split_digits: true,
            split_punctuation: true,
            unk_id: None,
            bos_id: None,
            eos_id: None,
        }
    }
}

#[inline(always)]
pub(crate) fn pair_key(left: u32, right: u32) -> u64 {
    ((left as u64) << 32) | (right as u64)
}

pub(crate) const INLINE_KEY_CAP: usize = 24;
pub(crate) const INLINE_VAL_CAP: usize = 8;
pub(crate) const TLS_CACHE_LIMIT: usize = 32_768;
pub(crate) const PAIR_CACHE_SIZE: usize = 4096;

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
    pub valid_bits: Vec<u64>,
    pub pair_cache: Vec<u64>,
}

impl TlsBpeScratch {
    fn new() -> Self {
        Self {
            tok_id: 0,
            cache: FastMap::with_capacity_and_hasher(4096, Default::default()),
            work: Vec::with_capacity(128),
            valid_bits: Vec::with_capacity(64),
            pair_cache: vec![u64::MAX; PAIR_CACHE_SIZE],
        }
    }

    #[inline]
    pub fn reset_for(&mut self, tok_id: u64) {
        if self.tok_id != tok_id {
            self.cache.clear();
            self.pair_cache.fill(u64::MAX);
            self.tok_id = tok_id;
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
    cache.insert(
        key,
        InlineTokenVal {
            len: slice.len() as u8,
            ids,
        },
    );
}

pub(crate) fn adaptive_chunk(n: usize, avg_bytes: usize) -> usize {
    let min_chunk = if avg_bytes >= 512 { 1 } else { 16 };
    (n / (rayon::current_num_threads() * 4).max(1)).max(min_chunk)
}

pub(crate) fn merge_chunks(
    chunks: Vec<(Vec<u32>, Vec<u32>)>,
    n_docs: usize,
) -> (Vec<u32>, Vec<u64>) {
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

pub(crate) fn bpe_merge_into_work(
    piece: &[u8],
    has_byte: &[bool; 256],
    byte_to_id: &[u32; 256],
    unk_id: Option<u32>,
    pair_ranks: &FastMap<u64, (u32, u32)>,
    work: &mut Vec<u32>,
) {
    work.clear();
    for &b in piece {
        if has_byte[b as usize] {
            work.push(byte_to_id[b as usize]);
        } else if let Some(u) = unk_id {
            work.push(u);
        }
    }
    while work.len() >= 2 {
        let mut best_rank = u32::MAX;
        let mut best_idx = usize::MAX;
        let mut best_merged = 0u32;
        for i in 0..(work.len() - 1) {
            if let Some(&(rank, merged)) = pair_ranks.get(&pair_key(work[i], work[i + 1]))
                && rank < best_rank
            {
                best_rank = rank;
                best_idx = i;
                best_merged = merged;
            }
        }
        if best_idx == usize::MAX {
            break;
        }
        let (lt, rt) = (work[best_idx], work[best_idx + 1]);
        let (mut read, mut write, n) = (0, 0, work.len());
        while read < n {
            if read + 1 < n && work[read] == lt && work[read + 1] == rt {
                work[write] = best_merged;
                read += 2;
            } else {
                work[write] = work[read];
                read += 1;
            }
            write += 1;
        }
        work.truncate(write);
    }
}

/// O(N log N) indexed doubly-linked-list + min-heap BPE merger.
/// Matches both proper and improper (dynamic priority-queue) vocabularies.
pub(crate) fn heap_bpe_merge_into_work(
    piece: &[u8],
    has_byte: &[bool; 256],
    byte_to_id: &[u32; 256],
    unk_id: Option<u32>,
    pair_ranks: &FastMap<u64, (u32, u32)>,
    work: &mut Vec<u32>,
) {
    const NONE: u32 = u32::MAX;
    work.clear();
    for &b in piece {
        if has_byte[b as usize] {
            work.push(byte_to_id[b as usize]);
        } else if let Some(u) = unk_id {
            work.push(u);
        }
    }
    let n = work.len();
    if n < 2 {
        return;
    }

    let mut prev: Vec<u32> = (0..n)
        .map(|i| if i == 0 { NONE } else { (i - 1) as u32 })
        .collect();
    let mut nxt: Vec<u32> = (0..n)
        .map(|i| if i + 1 == n { NONE } else { (i + 1) as u32 })
        .collect();
    let mut alive = vec![1u8; n];
    let mut heap: BinaryHeap<Reverse<(u32, u32, u32, u32)>> = BinaryHeap::with_capacity(n);

    for i in 0..(n - 1) {
        if let Some(&(r, mid)) = pair_ranks.get(&pair_key(work[i], work[i + 1])) {
            heap.push(Reverse((r, i as u32, (i + 1) as u32, mid)));
        }
    }

    while let Some(Reverse((r, l, ri, mid))) = heap.pop() {
        let (lu, ru) = (l as usize, ri as usize);
        if alive[lu] == 0 || alive[ru] == 0 || nxt[lu] != ri {
            continue;
        }
        let Some(&(cur_r, cur_mid)) = pair_ranks.get(&pair_key(work[lu], work[ru])) else {
            continue;
        };
        if cur_r != r || cur_mid != mid {
            continue;
        }
        work[lu] = mid;
        alive[ru] = 0;
        let nn = nxt[ru];
        nxt[lu] = nn;
        if nn != NONE {
            prev[nn as usize] = l;
            if let Some(&(nr, nmid)) = pair_ranks.get(&pair_key(work[lu], work[nn as usize])) {
                heap.push(Reverse((nr, l, nn, nmid)));
            }
        }
        let pp = prev[lu];
        if pp != NONE
            && let Some(&(pr, pmid)) = pair_ranks.get(&pair_key(work[pp as usize], work[lu]))
        {
            heap.push(Reverse((pr, pp, l, pmid)));
        }
    }

    let mut write = 0usize;
    let mut cur = 0u32;
    while cur != NONE {
        let cu = cur as usize;
        work[write] = work[cu];
        write += 1;
        cur = nxt[cu];
    }
    work.truncate(write);
}

pub(crate) fn find_next_special(
    text: &str,
    cursor: usize,
    specials: &[(String, u32)],
) -> Option<(usize, usize, u32)> {
    let mut next_match: Option<(usize, usize, u32)> = None;
    for (st, id) in specials {
        if let Some(rel) = text[cursor..].find(st.as_str()) {
            let pos = cursor + rel;
            if next_match.is_none_or(|(best_pos, _, _)| pos < best_pos) {
                next_match = Some((pos, st.len(), *id));
            }
        }
    }
    next_match
}
