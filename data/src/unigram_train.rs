//! Rust SentencePiece / Unigram LM trainer using Forward-Backward EM,
//! pure-math Digamma M-step, and loss-based iterative vocabulary pruning.

use hashbrown::HashMap;
use rayon::prelude::*;

use crate::error::{DataLoaderError, Result};
use crate::string_tensor::StringTensor;
use crate::unigram_ffbs::logaddexp;
use crate::unigram_json::normalize_unigram_text;
use crate::unigram_proto::{METASPACE, PieceType, UnigramConfig, UnigramPiece};
use crate::unigram_tokenizer::UnigramTokenizer;
use crate::unigram_trie::UnigramTrie;

const MAX_SEED_CHARS: usize = 16;
const SEED_MULTIPLIER: usize = 4;
const SHRINKING_FACTOR: f64 = 0.75;
const EM_SUB_ITERS: usize = 2;

/// Pure-math Digamma psi(x) for x > 0 (accurate to < 1e-12 across all x > 0).
#[inline]
pub(crate) fn digamma(mut x: f64) -> f64 {
    let mut res = 0.0f64;
    while x < 6.0 {
        res -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    res + x.ln()
        - 0.5 * inv
        - inv2
            * (1.0 / 12.0
                - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0 - inv2 / 132.0))))
}

/// Trains a `UnigramTokenizer` from a corpus indexed by `0..n` via `get(i)`.
pub fn train_unigram_corpus<'a, F>(
    n: usize,
    get: F,
    vocab_size: usize,
    special_tokens: Vec<String>,
    mut cfg: UnigramConfig,
) -> Result<UnigramTokenizer>
where
    F: Fn(usize) -> Option<&'a str> + Sync,
{
    let byte_reserve = if cfg.byte_fallback { 256 } else { 0 };
    let base_specials = build_special_list(&special_tokens);
    let min_vocab = base_specials.len() + byte_reserve + 1;
    if vocab_size < min_vocab {
        return Err(DataLoaderError::InvalidConfig(format!(
            "vocab_size ({vocab_size}) must be at least {min_vocab} (specials + byte_fallback + 1)"
        )));
    }

    // 1. Normalize corpus segments and collect word/piece frequency map in parallel.
    let mut word_counts: HashMap<String, u64> = (0..n)
        .into_par_iter()
        .fold(HashMap::<String, u64>::new, |mut acc, i| {
            if let Some(raw) = get(i)
                && !raw.is_empty()
            {
                let norm = normalize_unigram_text(raw, cfg);
                for seg in split_training_segments(&norm, cfg.split_digits) {
                    if !seg.is_empty() {
                        *acc.entry(seg.to_owned()).or_insert(0) += 1;
                    }
                }
            }
            acc
        })
        .reduce(HashMap::new, |mut a, b| {
            for (k, v) in b {
                *a.entry(k).or_insert(0) += v;
            }
            a
        });

    if word_counts.is_empty() {
        word_counts.insert(METASPACE.to_string(), 1);
    }

    // 2. Build seed vocabulary (all single chars + top frequent substrings up to seed_limit).
    let target_normal = vocab_size - base_specials.len() - byte_reserve;
    let seed_limit = (target_normal * SEED_MULTIPLIER).max(target_normal + 64);
    let mut sub_counts: HashMap<String, u64> = HashMap::new();
    let mut single_chars: HashMap<String, u64> = HashMap::new();

    for (w, &freq) in &word_counts {
        let char_pos: Vec<usize> = w
            .char_indices()
            .map(|(i, _)| i)
            .chain(Some(w.len()))
            .collect();
        let nc = char_pos.len() - 1;
        for i in 0..nc {
            let ch = &w[char_pos[i]..char_pos[i + 1]];
            *single_chars.entry(ch.to_owned()).or_insert(0) += freq;
            let max_end = (i + MAX_SEED_CHARS).min(nc);
            for j in (i + 2)..=max_end {
                let sub = &w[char_pos[i]..char_pos[j]];
                if cfg.split_digits && sub.chars().any(|c| c.is_ascii_digit()) {
                    continue;
                }
                *sub_counts.entry(sub.to_owned()).or_insert(0) += freq;
            }
        }
    }

    let mut ranked_subs: Vec<(String, u64)> = sub_counts.into_iter().collect();
    ranked_subs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut active: Vec<UnigramPiece> =
        Vec::with_capacity(seed_limit.min(ranked_subs.len() + single_chars.len()));
    let mut total_freq = 0.0f64;

    let mut singles_sorted: Vec<(String, u64)> = single_chars.into_iter().collect();
    singles_sorted.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (ch, f) in &singles_sorted {
        total_freq += *f as f64;
        active.push(UnigramPiece {
            piece: ch.clone(),
            score: (*f as f64).ln(),
            kind: PieceType::Normal,
        });
    }
    let multi_budget = seed_limit.saturating_sub(active.len());
    for (sub, f) in ranked_subs.into_iter().take(multi_budget) {
        total_freq += f as f64;
        active.push(UnigramPiece {
            piece: sub,
            score: (f as f64).ln(),
            kind: PieceType::Normal,
        });
    }
    let log_tot = total_freq.max(1.0).ln();
    for p in &mut active {
        p.score -= log_tot;
    }

    let words_vec: Vec<(String, f64)> = word_counts
        .into_iter()
        .map(|(w, c)| (w, c as f64))
        .collect();

    // 3. Iterative EM + loss-based pruning until active.len() <= target_normal.
    loop {
        let mut expected = vec![0.0f64; active.len()];
        for _ in 0..EM_SUB_ITERS {
            let trie = UnigramTrie::build(&active);
            expected = run_em_e_step(&words_vec, &trie, active.len());
            run_em_m_step(&mut active, &expected);
        }

        if active.len() <= target_normal {
            break;
        }

        let desired = ((active.len() as f64 * SHRINKING_FACTOR) as usize)
            .max(target_normal)
            .min(active.len().saturating_sub(1));
        let trie = UnigramTrie::build(&active);
        prune_vocab(&mut active, &expected, &trie, desired, cfg.byte_fallback);
        if active.len() <= target_normal || active.len() == desired && desired == target_normal {
            break;
        }
    }

    // Final EM polish on the pruned vocabulary.
    let trie = UnigramTrie::build(&active);
    let expected = run_em_e_step(&words_vec, &trie, active.len());
    run_em_m_step(&mut active, &expected);

    // 4. Assemble final vocabulary: specials -> BYTE tokens -> NORMAL pieces.
    let mut final_pieces: Vec<UnigramPiece> = Vec::with_capacity(vocab_size);
    for (idx, sp) in base_specials.iter().enumerate() {
        let kind = if idx == 0 {
            PieceType::Unknown
        } else {
            PieceType::Control
        };
        final_pieces.push(UnigramPiece {
            piece: sp.clone(),
            score: 0.0,
            kind,
        });
    }
    cfg.unk_id = Some(0);
    cfg.bos_id = base_specials
        .iter()
        .position(|s| s == "<s>")
        .map(|i| i as u32);
    cfg.eos_id = base_specials
        .iter()
        .position(|s| s == "</s>")
        .map(|i| i as u32);
    cfg.pad_id = base_specials
        .iter()
        .position(|s| s == "<pad>")
        .map(|i| i as u32);

    if cfg.byte_fallback {
        for b in 0u8..=255 {
            final_pieces.push(UnigramPiece {
                piece: format!("<0x{b:02X}>"),
                score: 0.0,
                kind: PieceType::Byte,
            });
        }
    }

    // Sort normal pieces by descending score for deterministic ID assignment.
    active.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.piece.cmp(&b.piece))
    });
    for p in active.into_iter().take(target_normal) {
        final_pieces.push(p);
    }

    UnigramTokenizer::from_parts(final_pieces, cfg)
}

fn build_special_list(user_specials: &[String]) -> Vec<String> {
    let mut out = vec!["<unk>".to_owned(), "<s>".to_owned(), "</s>".to_owned()];
    for s in user_specials {
        if !out.contains(s) {
            out.push(s.clone());
        }
    }
    out
}

fn split_training_segments(text: &str, split_digits: bool) -> Vec<&str> {
    if !split_digits {
        return text.split_inclusive(METASPACE).collect();
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        if ch.is_ascii_digit() {
            if idx > start {
                out.push(&text[start..idx]);
            }
            out.push(&text[idx..idx + ch.len_utf8()]);
            start = idx + ch.len_utf8();
        } else if ch == METASPACE && idx > start {
            out.push(&text[start..idx]);
            start = idx;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// Forward-Backward E-step in f64 log-space over unique training segments.
fn run_em_e_step(words: &[(String, f64)], trie: &UnigramTrie, vocab_len: usize) -> Vec<f64> {
    words
        .par_iter()
        .fold(
            || vec![0.0f64; vocab_len],
            |mut counts, (w, freq)| {
                let bytes = w.as_bytes();
                let n = bytes.len();
                let char_pos: Vec<usize> =
                    w.char_indices().map(|(i, _)| i).chain(Some(n)).collect();
                let nc = char_pos.len() - 1;

                let mut edges: Vec<(usize, usize, u32, f64)> = Vec::with_capacity(nc * 3);
                for &s in &char_pos[..nc] {
                    trie.for_each_prefix(bytes, s, |e, tid, sc| {
                        edges.push((s, e, tid, sc));
                    });
                }

                let mut alpha = vec![f64::NEG_INFINITY; n + 1];
                alpha[0] = 0.0;
                for &(s, e, _, sc) in &edges {
                    if alpha[s].is_finite() {
                        alpha[e] = logaddexp(alpha[e], alpha[s] + sc);
                    }
                }
                let log_z = alpha[n];
                if !log_z.is_finite() {
                    return counts;
                }

                let mut beta = vec![f64::NEG_INFINITY; n + 1];
                beta[n] = 0.0;
                for &(s, e, _, sc) in edges.iter().rev() {
                    if beta[e].is_finite() {
                        beta[s] = logaddexp(beta[s], beta[e] + sc);
                    }
                }

                for &(s, e, tid, sc) in &edges {
                    if alpha[s].is_finite() && beta[e].is_finite() {
                        let post = (alpha[s] + sc + beta[e] - log_z).exp();
                        counts[tid as usize] += freq * post;
                    }
                }
                counts
            },
        )
        .reduce(
            || vec![0.0f64; vocab_len],
            |mut a, b| {
                for (dst, src) in a.iter_mut().zip(b) {
                    *dst += src;
                }
                a
            },
        )
}

/// Variational Bayes Digamma M-step: `score[i] = psi(c_i) - psi(sum c)`.
fn run_em_m_step(active: &mut [UnigramPiece], expected: &[f64]) {
    let total: f64 = expected.iter().map(|&c| c.max(1e-12)).sum();
    let psi_total = digamma(total.max(1e-12));
    for (p, &c) in active.iter_mut().zip(expected.iter()) {
        p.score = digamma(c.max(1e-12)) - psi_total;
    }
}

/// Prunes lowest-loss multi-char pieces down to `desired` using alternative Viterbi score.
fn prune_vocab(
    active: &mut Vec<UnigramPiece>,
    expected: &[f64],
    trie: &UnigramTrie,
    desired: usize,
    byte_fallback: bool,
) {
    let mut keep_scores: Vec<(usize, f64)> = Vec::with_capacity(active.len());
    for (idx, p) in active.iter().enumerate() {
        let is_single_char = p.piece.chars().count() <= 1;
        if is_single_char && (!byte_fallback || p.piece == METASPACE.to_string()) {
            keep_scores.push((idx, f64::INFINITY));
            continue;
        }
        let c = expected[idx];
        if c < 0.5 && !is_single_char {
            keep_scores.push((idx, f64::NEG_INFINITY));
            continue;
        }
        let alt = alternative_viterbi_score(&p.piece, idx as u32, trie);
        let loss = if alt.is_finite() {
            c.max(1e-12) * (p.score - alt)
        } else {
            f64::INFINITY
        };
        keep_scores.push((idx, loss));
    }

    keep_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut keep_mask = vec![false; active.len()];
    for &(idx, _) in keep_scores.iter().take(desired) {
        keep_mask[idx] = true;
    }
    let mut i = 0usize;
    active.retain(|_| {
        let k = keep_mask[i];
        i += 1;
        k
    });
}

fn alternative_viterbi_score(piece: &str, exclude_id: u32, trie: &UnigramTrie) -> f64 {
    let bytes = piece.as_bytes();
    let n = bytes.len();
    let mut dp = vec![f64::NEG_INFINITY; n + 1];
    dp[0] = 0.0;
    for (s, _) in piece.char_indices() {
        let base = dp[s];
        if !base.is_finite() {
            continue;
        }
        trie.for_each_prefix(bytes, s, |e, tid, sc| {
            if tid != exclude_id && base + sc > dp[e] {
                dp[e] = base + sc;
            }
        });
    }
    dp[n]
}

impl UnigramTokenizer {
    pub fn train_from_texts(
        texts: &[&str],
        vocab_size: usize,
        special_tokens: Vec<String>,
        cfg: UnigramConfig,
    ) -> Result<Self> {
        train_unigram_corpus(
            texts.len(),
            |i| texts.get(i).copied(),
            vocab_size,
            special_tokens,
            cfg,
        )
    }

    pub fn train_from_string_tensor(
        st: &StringTensor,
        vocab_size: usize,
        special_tokens: Vec<String>,
        cfg: UnigramConfig,
    ) -> Result<Self> {
        train_unigram_corpus(st.len(), |i| st.get(i), vocab_size, special_tokens, cfg)
    }
}
