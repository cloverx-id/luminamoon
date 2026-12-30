//! Linear-time Backtrack BPE encoder using a Double-Array Trie, direct-mapped pair cache,
//! and compact u64 bitset.
//!
//! For proper byte-level BPE vocabularies (verified at load time), `BacktrackBpe`
//! encodes arbitrarily long pieces in O(N) time using 1-index-per-byte Double-Array
//! transitions, 3-way tie-breaking `is_valid_pair_with_limit`, and a monotonic cleared
//! bitset. Pathological nested traps exceeding the step budget fall back to O(N log N)
//! `heap_bpe_merge_into_work`.

use hashbrown::HashMap;

use crate::bpe_cache::{FastMap, PAIR_CACHE_SIZE, pair_key};

const NONE: u32 = u32::MAX;
const PAIR_CACHE_MASK: usize = PAIR_CACHE_SIZE - 1;

/// Double-Array Trie + merge metadata for linear-time BPE encoding.
pub(crate) struct BacktrackBpe {
    da_base: Vec<i32>,
    da_check: Vec<u32>,
    da_tok: Vec<u32>,
    rank: Vec<u32>,
    split_left: Vec<u32>,
    split_right: Vec<u32>,
    next_prefix: Vec<u32>,
    tok_len: Vec<u16>,
    pair_rank: FastMap<u64, u32>,
}

struct BuildTrieNode {
    tok: u32,
    edges: Vec<(u8, u32)>,
}

impl BacktrackBpe {
    /// Verifies proper BPE invariants at load time and builds the Double-Array Trie.
    /// Returns `None` if the vocabulary is improper, lacks full 256-byte coverage,
    /// exceeds 31-bit token IDs, or contains duplicate reachable byte strings.
    pub(crate) fn try_build(
        vocab_pool: &[u8],
        vocab_spans: &[(u32, u16)],
        byte_to_id: &[u32; 256],
        has_byte: &[bool; 256],
        merges_list: &[(u32, u32, u32)],
    ) -> Option<Self> {
        let vocab_size = vocab_spans.len();
        if vocab_size == 0 || vocab_size >= (1 << 31) || !has_byte.iter().all(|&b| b) {
            return None;
        }

        let mut is_reachable = vec![false; vocab_size];
        let mut rank = vec![0u32; vocab_size];
        let mut split_left = vec![NONE; vocab_size];
        let mut split_right = vec![NONE; vocab_size];

        for (b, &tid_u32) in byte_to_id.iter().enumerate() {
            let tid = tid_u32 as usize;
            if tid >= vocab_size {
                return None;
            }
            let bs = span_bytes(vocab_pool, vocab_spans[tid]);
            if bs.len() != 1 || bs[0] != b as u8 {
                return None;
            }
            is_reachable[tid] = true;
            rank[tid] = 0;
        }

        let mut pair_rank: FastMap<u64, u32> =
            FastMap::with_capacity_and_hasher(merges_list.len(), Default::default());

        for (idx, &(l, r, m)) in merges_list.iter().enumerate() {
            let rk = u32::try_from(idx + 1).ok()?;
            let (lu, ru, mu) = (l as usize, r as usize, m as usize);
            if lu >= vocab_size || ru >= vocab_size || mu >= vocab_size {
                return None;
            }
            if pair_rank.insert(pair_key(l, r), rk).is_some() {
                return None;
            }
            if !is_reachable[lu] || !is_reachable[ru] {
                continue;
            }
            if rank[lu] >= rk || rank[ru] >= rk {
                return None;
            }
            if !is_valid_pair_with_limit(&pair_rank, &rank, &split_left, &split_right, l, r, rk) {
                continue;
            }
            if is_reachable[mu] {
                return None;
            }
            let lb = span_bytes(vocab_pool, vocab_spans[lu]);
            let rb = span_bytes(vocab_pool, vocab_spans[ru]);
            let mb = span_bytes(vocab_pool, vocab_spans[mu]);
            if mb.len() != lb.len() + rb.len() || &mb[..lb.len()] != lb || &mb[lb.len()..] != rb {
                return None;
            }
            is_reachable[mu] = true;
            rank[mu] = rk;
            split_left[mu] = l;
            split_right[mu] = r;
        }

        // Reject improper dictionaries where an earlier skipped merge later became reachable.
        for (idx, &(l, r, _)) in merges_list.iter().enumerate() {
            let rk = (idx + 1) as u32;
            let (lu, ru) = (l as usize, r as usize);
            if is_reachable[lu] && is_reachable[ru] && (rank[lu] >= rk || rank[ru] >= rk) {
                return None;
            }
        }

        // Verify unique byte strings among reachable tokens.
        let mut seen_bytes: HashMap<&[u8], u32> = HashMap::with_capacity(vocab_size);
        for (tid, &reachable) in is_reachable.iter().enumerate() {
            if reachable {
                let bs = span_bytes(vocab_pool, vocab_spans[tid]);
                if seen_bytes.insert(bs, tid as u32).is_some() {
                    return None;
                }
            }
        }

        // Build temporary trie over reachable tokens only.
        let mut nodes = vec![BuildTrieNode {
            tok: NONE,
            edges: Vec::new(),
        }];
        let mut root_children = [NONE; 256];
        for (tid, &reachable) in is_reachable.iter().enumerate() {
            let bs = if reachable {
                span_bytes(vocab_pool, vocab_spans[tid])
            } else {
                &[]
            };
            if bs.is_empty() {
                continue;
            }
            let first = bs[0] as usize;
            let mut cur = root_children[first];
            if cur == NONE {
                cur = nodes.len() as u32;
                nodes.push(BuildTrieNode {
                    tok: NONE,
                    edges: Vec::new(),
                });
                root_children[first] = cur;
            }
            for &b in &bs[1..] {
                cur = match nodes[cur as usize].edges.iter().find(|&&(eb, _)| eb == b) {
                    Some(&(_, tgt)) => tgt,
                    None => {
                        let nxt = nodes.len() as u32;
                        nodes[cur as usize].edges.push((b, nxt));
                        nodes.push(BuildTrieNode {
                            tok: NONE,
                            edges: Vec::new(),
                        });
                        nxt
                    }
                };
            }
            nodes[cur as usize].tok = tid as u32;
        }

        let (da_base, da_check, da_tok) = build_double_array(&mut nodes, &root_children)?;

        let tok_len: Vec<u16> = vocab_spans.iter().map(|&(_, l)| l).collect();
        let mut engine = Self {
            da_base,
            da_check,
            da_tok,
            rank,
            split_left,
            split_right,
            next_prefix: vec![NONE; vocab_size],
            tok_len,
            pair_rank,
        };

        // Precompute next_prefix[tid]: longest proper reachable prefix token of bytes(tid).
        for (tid, &reachable) in is_reachable.iter().enumerate() {
            if !reachable {
                continue;
            }
            let bs = span_bytes(vocab_pool, vocab_spans[tid]);
            if bs.len() <= 1 {
                continue;
            }
            let mut state = 1usize + bs[0] as usize;
            let mut last_valid = engine.da_tok[state];
            for &b in &bs[1..bs.len() - 1] {
                let base = engine.da_base[state];
                state = base as usize + b as usize;
                let t = engine.da_tok[state];
                if t != NONE {
                    last_valid = t;
                }
            }
            engine.next_prefix[tid] = last_valid;
        }

        Some(engine)
    }

    #[inline(always)]
    fn longest_match(&self, data: &[u8], pos: usize) -> u32 {
        let mut state = 1usize + data[pos] as usize;
        let mut best = self.da_tok[state];
        let mut i = pos + 1;
        let n = data.len();
        let da_base = &self.da_base;
        let da_check = &self.da_check;
        let da_tok = &self.da_tok;
        while i < n {
            let base = da_base[state];
            if base < 0 {
                break;
            }
            let nxt = base as usize + data[i] as usize;
            if da_check[nxt] != state as u32 {
                break;
            }
            state = nxt;
            let t = da_tok[state];
            if t != NONE {
                best = t;
            }
            i += 1;
        }
        best
    }

    /// Encodes `data` into `work` using linear-time monotonic backtracking.
    /// Returns `false` if the adversarial step budget is exceeded so the caller
    /// can fall back to O(N log N) `heap_bpe_merge_into_work`.
    pub(crate) fn encode_into(
        &self,
        data: &[u8],
        valid_bits: &mut Vec<u64>,
        pair_cache: &mut [u64],
        work: &mut Vec<u32>,
    ) -> bool {
        let n = data.len();
        work.clear();
        if n == 0 {
            return true;
        }
        let n_words = (n + 64) >> 6;
        valid_bits.clear();
        valid_bits.resize(n_words, u64::MAX);

        let max_steps = n.saturating_mul(16).saturating_add(1024);
        let mut steps = 0usize;
        let mut pos = 0usize;
        let mut next_tok = self.longest_match(data, 0);

        while pos < n {
            steps += 1;
            if steps > max_steps {
                return false;
            }
            if next_tok != NONE {
                let end_pos = pos + self.tok_len[next_tok as usize] as usize;
                let end_valid = ((valid_bits[end_pos >> 6] >> (end_pos & 63)) & 1) != 0;
                if end_valid {
                    let pair_ok = match work.last() {
                        None => true,
                        Some(&prev_tok) => {
                            let slot = ((prev_tok.wrapping_mul(0x9E37_79B1)
                                ^ next_tok.wrapping_mul(0x85EB_CA77))
                                as usize)
                                & PAIR_CACHE_MASK;
                            let key_bits = ((prev_tok as u64) << 33) | ((next_tok as u64) << 1);
                            let entry = pair_cache[slot];
                            if (entry & !1u64) == key_bits {
                                (entry & 1u64) != 0
                            } else {
                                let ok = is_valid_pair_with_limit(
                                    &self.pair_rank,
                                    &self.rank,
                                    &self.split_left,
                                    &self.split_right,
                                    prev_tok,
                                    next_tok,
                                    u32::MAX,
                                );
                                pair_cache[slot] = key_bits | (ok as u64);
                                ok
                            }
                        }
                    };
                    if pair_ok {
                        work.push(next_tok);
                        pos = end_pos;
                        if pos < n {
                            next_tok = self.longest_match(data, pos);
                        }
                        continue;
                    }
                }
                next_tok = self.next_prefix[next_tok as usize];
            } else {
                valid_bits[pos >> 6] &= !(1u64 << (pos & 63));
                let Some(prev_tok) = work.pop() else {
                    return false;
                };
                pos -= self.tok_len[prev_tok as usize] as usize;
                next_tok = self.next_prefix[prev_tok as usize];
            }
        }
        true
    }
}

/// Flattens temporary trie into a classic Aoe Double-Array Trie with root children at 1..=256.
fn build_double_array(
    nodes: &mut [BuildTrieNode],
    root_children: &[u32; 256],
) -> Option<(Vec<i32>, Vec<u32>, Vec<u32>)> {
    let init_cap = (nodes.len() * 2).max(512) + 256;
    let mut da_base = vec![-1i32; init_cap];
    let mut da_check = vec![NONE; init_cap];
    let mut da_tok = vec![NONE; init_cap];

    // Root is slot 0; its 256 byte children occupy fixed slots 1..=256.
    da_base[0] = 1;
    let mut queue: Vec<(u32, usize)> = Vec::with_capacity(nodes.len());
    for (b, &child) in root_children.iter().enumerate() {
        let slot = 1 + b;
        da_check[slot] = 0;
        da_tok[slot] = nodes[child as usize].tok;
        if !nodes[child as usize].edges.is_empty() {
            queue.push((child, slot));
        }
    }

    let mut first_free = 257usize;
    let mut q_idx = 0usize;
    while q_idx < queue.len() {
        let (node_id, da_state) = queue[q_idx];
        q_idx += 1;
        nodes[node_id as usize]
            .edges
            .sort_unstable_by_key(|&(b, _)| b);
        let first_b = nodes[node_id as usize].edges[0].0 as usize;

        while first_free < da_check.len() && da_check[first_free] != NONE {
            first_free += 1;
        }
        let mut base = first_free.saturating_sub(first_b).max(257);
        loop {
            let need = base + 256;
            if need >= da_check.len() {
                let new_len = (need + 256).max(da_check.len() * 2);
                da_base.resize(new_len, -1);
                da_check.resize(new_len, NONE);
                da_tok.resize(new_len, NONE);
            }
            if nodes[node_id as usize]
                .edges
                .iter()
                .all(|&(b, _)| da_check[base + b as usize] == NONE)
            {
                break;
            }
            base += 1;
        }
        da_base[da_state] = i32::try_from(base).ok()?;
        let edges = std::mem::take(&mut nodes[node_id as usize].edges);
        for (b, child) in edges {
            let child_slot = base + b as usize;
            da_check[child_slot] = da_state as u32;
            da_tok[child_slot] = nodes[child as usize].tok;
            if !nodes[child as usize].edges.is_empty() {
                queue.push((child, child_slot));
            }
        }
    }

    // Pad trailing 256 slots so `da_check[base + byte]` is always in-bounds without extra checks.
    let used = da_check.iter().rposition(|&c| c != NONE).unwrap_or(256) + 257;
    da_base.truncate(used);
    da_check.truncate(used);
    da_tok.truncate(used);
    Some((da_base, da_check, da_tok))
}

#[inline(always)]
fn span_bytes(pool: &[u8], span: (u32, u16)) -> &[u8] {
    let off = span.0 as usize;
    &pool[off..off + span.1 as usize]
}

#[inline]
fn is_valid_pair_with_limit(
    pair_rank: &FastMap<u64, u32>,
    rank: &[u32],
    split_left: &[u32],
    split_right: &[u32],
    mut u: u32,
    mut v: u32,
    mut limit: u32,
) -> bool {
    loop {
        if let Some(&r) = pair_rank.get(&pair_key(u, v))
            && r < limit
        {
            return false;
        }
        let ru = rank[u as usize];
        let rv = rank[v as usize];
        if ru == 0 && rv == 0 {
            return true;
        }
        if ru > rv {
            u = split_right[u as usize];
            limit = limit.min(ru);
        } else if rv > ru {
            v = split_left[v as usize];
            limit = limit.min(rv.saturating_add(1));
        } else {
            // Left-to-right tie-breaking lets u consume split_right[u] before boundary beats v.
            u = split_right[u as usize];
            v = split_left[v as usize];
            limit = limit.min(ru);
        }
    }
}

#[cfg(test)]
#[path = "bpe_linear_tests.rs"]
mod tests;
