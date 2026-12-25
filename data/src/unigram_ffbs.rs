//! Kudo (2018) Forward-Filtering Backward-Sampling (FFBS) subword regularization
//! and log-space helpers for `UnigramTrie`.

use crate::unigram_trie::{NONE, TlsUnigramScratch, UnigramTrie, emit_backtracked};

impl UnigramTrie {
    /// Kudo (2018) Forward-Filtering Backward-Sampling (FFBS) subword regularization.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ffbs_sample(
        &self,
        seg: &str,
        alpha: f64,
        seed: u64,
        byte_fallback: bool,
        byte_to_id: &[Option<u32>; 256],
        unk_id: Option<u32>,
        scratch: &mut TlsUnigramScratch,
        out: &mut Vec<u32>,
    ) {
        if seg.is_empty() {
            return;
        }
        let bytes = seg.as_bytes();
        let n_bytes = bytes.len();

        scratch.char_starts.clear();
        for (idx, _) in seg.char_indices() {
            scratch.char_starts.push(idx);
        }
        scratch.char_starts.push(n_bytes);
        let n_chars = scratch.char_starts.len() - 1;

        scratch.in_head.clear();
        scratch.in_head.resize(n_bytes + 1, NONE);
        scratch.in_next.clear();
        scratch.in_prev.clear();
        scratch.in_tok.clear();
        scratch.in_score.clear();

        for ci in 0..n_chars {
            let start = scratch.char_starts[ci];
            let next_char = scratch.char_starts[ci + 1];
            let mut matched_single = false;
            self.for_each_prefix(bytes, start, |end, tok, sc| {
                if end == next_char {
                    matched_single = true;
                }
                let eid = scratch.in_prev.len() as u32;
                scratch.in_prev.push(start as u32);
                scratch.in_tok.push(tok);
                scratch.in_score.push(sc);
                scratch.in_next.push(scratch.in_head[end]);
                scratch.in_head[end] = eid;
            });
            if !matched_single {
                let eid = scratch.in_prev.len() as u32;
                scratch.in_prev.push(start as u32);
                scratch.in_tok.push(NONE);
                scratch.in_score.push(self.unk_penalty);
                scratch.in_next.push(scratch.in_head[next_char]);
                scratch.in_head[next_char] = eid;
            }
        }

        // Forward log-alpha pass in f64
        scratch.log_alpha.clear();
        scratch.log_alpha.resize(n_bytes + 1, f64::NEG_INFINITY);
        scratch.log_alpha[0] = 0.0;
        for ci in 1..=n_chars {
            let end = scratch.char_starts[ci];
            let mut acc = f64::NEG_INFINITY;
            let mut eid = scratch.in_head[end];
            while eid != NONE {
                let eu = eid as usize;
                let prev = scratch.in_prev[eu] as usize;
                let pa = scratch.log_alpha[prev];
                if pa.is_finite() {
                    acc = logaddexp(acc, pa + alpha * scratch.in_score[eu]);
                }
                eid = scratch.in_next[eu];
            }
            scratch.log_alpha[end] = acc;
        }

        // Backward categorical sampling with SplitMix64
        let mut rng_state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        scratch.rev_toks.clear();
        scratch.rev_spans.clear();
        let mut cur = n_bytes;
        while cur > 0 {
            let mut max_lp = f64::NEG_INFINITY;
            let mut eid = scratch.in_head[cur];
            while eid != NONE {
                let eu = eid as usize;
                let pa = scratch.log_alpha[scratch.in_prev[eu] as usize];
                if pa.is_finite() {
                    max_lp = max_lp.max(pa + alpha * scratch.in_score[eu]);
                }
                eid = scratch.in_next[eu];
            }
            let mut sum_w = 0.0f64;
            eid = scratch.in_head[cur];
            while eid != NONE {
                let eu = eid as usize;
                let pa = scratch.log_alpha[scratch.in_prev[eu] as usize];
                if pa.is_finite() {
                    sum_w += ((pa + alpha * scratch.in_score[eu]) - max_lp).exp();
                }
                eid = scratch.in_next[eu];
            }
            let u = splitmix64_f64(&mut rng_state) * sum_w;
            let mut acc = 0.0f64;
            let mut chosen_prev = 0usize;
            let mut chosen_tok = NONE;
            eid = scratch.in_head[cur];
            while eid != NONE {
                let eu = eid as usize;
                let prev = scratch.in_prev[eu] as usize;
                let pa = scratch.log_alpha[prev];
                if pa.is_finite() {
                    chosen_prev = prev;
                    chosen_tok = scratch.in_tok[eu];
                    acc += ((pa + alpha * scratch.in_score[eu]) - max_lp).exp();
                    if u <= acc {
                        break;
                    }
                }
                eid = scratch.in_next[eu];
            }
            scratch.rev_toks.push(chosen_tok);
            scratch.rev_spans.push((chosen_prev, cur));
            cur = chosen_prev;
        }

        let mut no_spans: Option<&mut Vec<(usize, usize)>> = None;
        emit_backtracked(
            bytes,
            &scratch.rev_toks,
            &scratch.rev_spans,
            byte_fallback,
            byte_to_id,
            unk_id,
            0,
            out,
            &mut no_spans,
        );
    }
}

#[inline(always)]
pub(crate) fn logaddexp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        b
    } else if b == f64::NEG_INFINITY {
        a
    } else {
        let m = a.max(b);
        m + (-(a - b).abs()).exp().ln_1p()
    }
}

#[inline(always)]
fn splitmix64_f64(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}
