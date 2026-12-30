//! Double-Array Trie, O(N * L_max) f64 Viterbi DP, and Kudo (2018)
//! Forward-Filtering Backward-Sampling (FFBS) for SentencePiece / Unigram LM.

use std::cell::RefCell;

use crate::unigram_proto::{PieceType, UnigramPiece};

pub(crate) const NONE: u32 = u32::MAX;

/// Reusable per-thread DP and FFBS scratch buffers (zero per-call heap allocations).
pub(crate) struct TlsUnigramScratch {
    pub dp_score: Vec<f64>,
    pub dp_prev: Vec<u32>,
    pub dp_tok: Vec<u32>,
    pub char_starts: Vec<usize>,
    pub rev_toks: Vec<u32>,
    pub rev_spans: Vec<(usize, usize)>,
    // Linked edge list per end char-index for FFBS forward-backward
    pub in_head: Vec<u32>,
    pub in_next: Vec<u32>,
    pub in_prev: Vec<u32>,
    pub in_tok: Vec<u32>,
    pub in_score: Vec<f64>,
    pub log_alpha: Vec<f64>,
}

impl TlsUnigramScratch {
    fn new() -> Self {
        Self {
            dp_score: Vec::with_capacity(256),
            dp_prev: Vec::with_capacity(256),
            dp_tok: Vec::with_capacity(256),
            char_starts: Vec::with_capacity(256),
            rev_toks: Vec::with_capacity(128),
            rev_spans: Vec::with_capacity(128),
            in_head: Vec::with_capacity(256),
            in_next: Vec::with_capacity(512),
            in_prev: Vec::with_capacity(512),
            in_tok: Vec::with_capacity(512),
            in_score: Vec::with_capacity(512),
            log_alpha: Vec::with_capacity(256),
        }
    }
}

thread_local! {
    pub(crate) static TLS_UNIGRAM: RefCell<TlsUnigramScratch> =
        RefCell::new(TlsUnigramScratch::new());
}

struct BuildNode {
    tok: u32,
    edges: Vec<(u8, u32)>,
}

/// Classic Aoe Double-Array Trie built over `NORMAL` and `USER_DEFINED` UTF-8 pieces only.
pub(crate) struct UnigramTrie {
    da_base: Vec<i32>,
    da_check: Vec<u32>,
    da_tok: Vec<u32>,
    scores: Vec<f64>,
    pub unk_penalty: f64,
}

impl UnigramTrie {
    /// Builds a Double-Array Trie containing only finite-scored `NORMAL` and `USER_DEFINED`
    /// pieces. `<0xXX>` `BYTE`, `CONTROL`, `UNKNOWN`, and `UNUSED` pieces are excluded so
    /// zero-scored byte tokens never shadow normal vocabulary pieces in Viterbi DP.
    pub(crate) fn build(pieces: &[UnigramPiece]) -> Self {
        let mut min_normal = f64::INFINITY;
        let mut scores = Vec::with_capacity(pieces.len());
        let mut nodes = vec![BuildNode {
            tok: NONE,
            edges: Vec::new(),
        }];

        for (tid, p) in pieces.iter().enumerate() {
            let sc = if p.score.is_finite() {
                p.score
            } else {
                f64::NEG_INFINITY
            };
            scores.push(sc);
            let allowed = matches!(p.kind, PieceType::Normal | PieceType::UserDefined);
            if !allowed || p.piece.is_empty() || !sc.is_finite() {
                continue;
            }
            if p.kind == PieceType::Normal && sc < min_normal {
                min_normal = sc;
            }
            let mut cur = 0usize;
            for &b in p.piece.as_bytes() {
                let hit = nodes[cur].edges.iter().find(|&&(eb, _)| eb == b);
                cur = match hit {
                    Some(&(_, nxt)) => nxt as usize,
                    None => {
                        let nxt = nodes.len() as u32;
                        nodes[cur].edges.push((b, nxt));
                        nodes.push(BuildNode {
                            tok: NONE,
                            edges: Vec::new(),
                        });
                        nxt as usize
                    }
                };
            }
            // Keep higher-scoring token if duplicate piece strings exist.
            let prev_tok = nodes[cur].tok;
            if prev_tok == NONE || sc > scores[prev_tok as usize] {
                nodes[cur].tok = tid as u32;
            }
        }

        let unk_penalty = if min_normal.is_finite() {
            min_normal - 10.0
        } else {
            -20.0
        };

        let (da_base, da_check, da_tok) = flatten_double_array(&mut nodes);
        Self {
            da_base,
            da_check,
            da_tok,
            scores,
            unk_penalty,
        }
    }

    /// Invokes `f(end_byte, tok_id, score)` for every trie prefix match starting at `start_byte`.
    #[inline(always)]
    pub(crate) fn for_each_prefix<F>(&self, bytes: &[u8], start_byte: usize, mut f: F)
    where
        F: FnMut(usize, u32, f64),
    {
        let mut state = 0usize;
        let da_base = &self.da_base;
        let da_check = &self.da_check;
        let da_tok = &self.da_tok;
        let scores = &self.scores;
        let n = bytes.len();
        let mut i = start_byte;
        while i < n {
            let base = da_base[state];
            if base < 0 {
                break;
            }
            let nxt = base as usize + bytes[i] as usize;
            if da_check[nxt] != state as u32 {
                break;
            }
            state = nxt;
            i += 1;
            let t = da_tok[state];
            if t != NONE {
                f(i, t, scores[t as usize]);
            }
        }
    }

    /// Optimal O(N * L_max) f64 Viterbi DP over UTF-8 char boundaries of `seg`.
    /// Appends emitted token IDs into `out` (and optional `(start, end)` byte spans into `spans`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn viterbi_encode(
        &self,
        seg: &str,
        byte_fallback: bool,
        byte_to_id: &[Option<u32>; 256],
        unk_id: Option<u32>,
        base_offset: usize,
        scratch: &mut TlsUnigramScratch,
        out: &mut Vec<u32>,
        mut spans: Option<&mut Vec<(usize, usize)>>,
    ) {
        if seg.is_empty() {
            return;
        }
        let bytes = seg.as_bytes();
        let n_bytes = bytes.len();

        // Collect UTF-8 char boundary byte offsets (0..=n_bytes).
        scratch.char_starts.clear();
        for (idx, _) in seg.char_indices() {
            scratch.char_starts.push(idx);
        }
        scratch.char_starts.push(n_bytes);
        let n_chars = scratch.char_starts.len() - 1;

        // DP arrays indexed directly by byte position 0..=n_bytes for O(1) trie relaxation.
        scratch.dp_score.clear();
        scratch.dp_score.resize(n_bytes + 1, f64::NEG_INFINITY);
        scratch.dp_prev.clear();
        scratch.dp_prev.resize(n_bytes + 1, NONE);
        scratch.dp_tok.clear();
        scratch.dp_tok.resize(n_bytes + 1, NONE);
        scratch.dp_score[0] = 0.0;

        for ci in 0..n_chars {
            let start = scratch.char_starts[ci];
            let next_char = scratch.char_starts[ci + 1];
            let base_sc = scratch.dp_score[start];
            if !base_sc.is_finite() {
                continue;
            }
            let mut matched_single = false;
            self.for_each_prefix(bytes, start, |end, tok, sc| {
                if end == next_char {
                    matched_single = true;
                }
                let cand = base_sc + sc;
                if cand > scratch.dp_score[end] {
                    scratch.dp_score[end] = cand;
                    scratch.dp_prev[end] = start as u32;
                    scratch.dp_tok[end] = tok;
                }
            });
            if !matched_single {
                let cand = base_sc + self.unk_penalty;
                if cand > scratch.dp_score[next_char] {
                    scratch.dp_score[next_char] = cand;
                    scratch.dp_prev[next_char] = start as u32;
                    scratch.dp_tok[next_char] = NONE; // Sentinel for OOV single char
                }
            }
        }

        // Backtrack from n_bytes -> 0
        scratch.rev_toks.clear();
        scratch.rev_spans.clear();
        let mut cur = n_bytes;
        while cur > 0 {
            let prev = scratch.dp_prev[cur] as usize;
            let tok = scratch.dp_tok[cur];
            scratch.rev_toks.push(tok);
            scratch.rev_spans.push((prev, cur));
            cur = prev;
        }

        emit_backtracked(
            bytes,
            &scratch.rev_toks,
            &scratch.rev_spans,
            byte_fallback,
            byte_to_id,
            unk_id,
            base_offset,
            out,
            &mut spans,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_backtracked(
    bytes: &[u8],
    rev_toks: &[u32],
    rev_spans: &[(usize, usize)],
    byte_fallback: bool,
    byte_to_id: &[Option<u32>; 256],
    unk_id: Option<u32>,
    base_offset: usize,
    out: &mut Vec<u32>,
    spans: &mut Option<&mut Vec<(usize, usize)>>,
) {
    let mut prev_was_unk = false;
    for idx in (0..rev_toks.len()).rev() {
        let tok = rev_toks[idx];
        let (s, e) = rev_spans[idx];
        if tok != NONE {
            out.push(tok);
            if let Some(sp) = spans.as_deref_mut() {
                sp.push((base_offset + s, base_offset + e));
            }
            prev_was_unk = false;
        } else if byte_fallback {
            for (bi, &b) in bytes[s..e].iter().enumerate() {
                if let Some(bid) = byte_to_id[b as usize] {
                    out.push(bid);
                    if let Some(sp) = spans.as_deref_mut() {
                        sp.push((base_offset + s + bi, base_offset + s + bi + 1));
                    }
                } else if let Some(u) = unk_id {
                    out.push(u);
                    if let Some(sp) = spans.as_deref_mut() {
                        sp.push((base_offset + s, base_offset + e));
                    }
                    break;
                }
            }
            prev_was_unk = false;
        } else if let Some(u) = unk_id {
            // SentencePiece `fuse_unk`: collapse consecutive OOV chars into a single <unk>.
            if prev_was_unk {
                if let Some(sp) = spans.as_deref_mut()
                    && let Some(last) = sp.last_mut()
                {
                    last.1 = base_offset + e;
                }
            } else {
                out.push(u);
                if let Some(sp) = spans.as_deref_mut() {
                    sp.push((base_offset + s, base_offset + e));
                }
                prev_was_unk = true;
            }
        }
    }
}

fn flatten_double_array(nodes: &mut [BuildNode]) -> (Vec<i32>, Vec<u32>, Vec<u32>) {
    let init_cap = (nodes.len() * 2).max(512) + 256;
    let mut da_base = vec![-1i32; init_cap];
    let mut da_check = vec![NONE; init_cap];
    let mut da_tok = vec![NONE; init_cap];

    let mut queue: Vec<(usize, usize)> = Vec::with_capacity(nodes.len());
    if !nodes[0].edges.is_empty() {
        queue.push((0, 0));
    }

    let mut first_free = 1usize;
    let mut q_idx = 0usize;
    while q_idx < queue.len() {
        let (node_id, da_state) = queue[q_idx];
        q_idx += 1;
        nodes[node_id].edges.sort_unstable_by_key(|&(b, _)| b);
        let first_b = nodes[node_id].edges[0].0 as usize;

        while first_free < da_check.len() && da_check[first_free] != NONE {
            first_free += 1;
        }
        let mut base = first_free.saturating_sub(first_b).max(1);
        loop {
            let need = base + 256;
            if need >= da_check.len() {
                let new_len = (need + 256).max(da_check.len() * 2);
                da_base.resize(new_len, -1);
                da_check.resize(new_len, NONE);
                da_tok.resize(new_len, NONE);
            }
            if nodes[node_id]
                .edges
                .iter()
                .all(|&(b, _)| da_check[base + b as usize] == NONE)
            {
                break;
            }
            base += 1;
        }
        da_base[da_state] = base as i32;
        let edges = std::mem::take(&mut nodes[node_id].edges);
        for (b, child) in edges {
            let child_slot = base + b as usize;
            da_check[child_slot] = da_state as u32;
            da_tok[child_slot] = nodes[child as usize].tok;
            if !nodes[child as usize].edges.is_empty() {
                queue.push((child as usize, child_slot));
            }
        }
    }

    let used = da_check.iter().rposition(|&c| c != NONE).unwrap_or(0) + 257;
    da_base.truncate(used);
    da_check.truncate(used);
    da_tok.truncate(used);
    (da_base, da_check, da_tok)
}
