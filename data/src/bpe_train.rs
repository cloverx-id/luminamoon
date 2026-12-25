use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rayon::prelude::*;

use crate::bpe_cache::{FastMap, TokenizerConfig, pair_key};
use crate::bpe_norm::{NormalizerMode, normalize_text};
use crate::bpe_pretok::{PreTokenizerMode, for_each_piece};
use crate::bpe_tokenizer::FastBPETokenizer;
use crate::error::{DataLoaderError, Result};

struct WordEntry {
    ids: Vec<u32>,
    count: i64,
}

#[inline]
fn is_borrowed_piece_fast_path(cfg: TokenizerConfig) -> bool {
    cfg.normalizer == NormalizerMode::None && !cfg.lowercase && !cfg.add_prefix_space
}

fn count_pieces_owned(text: &str, cfg: TokenizerConfig, acc: &mut FastMap<Vec<u8>, u64>) {
    if text.is_empty() {
        return;
    }
    let norm = normalize_text(text, cfg.normalizer, cfg.lowercase);
    let seg = norm.as_ref();
    let owned = (cfg.add_prefix_space && !seg.starts_with(' ')).then(|| format!(" {seg}"));
    let target = owned.as_deref().unwrap_or(seg);
    for_each_piece(
        target,
        cfg.pretokenizer,
        cfg.split_digits,
        cfg.split_punctuation,
        |piece| {
            if !piece.is_empty() && piece.len() <= 256 {
                if let Some(cnt) = acc.get_mut(piece) {
                    *cnt += 1;
                } else {
                    acc.insert(piece.to_vec(), 1);
                }
            }
        },
    );
}

#[inline]
fn count_pieces_borrowed<'a>(
    text: &'a str,
    cfg: TokenizerConfig,
    acc: &mut FastMap<&'a [u8], u64>,
) {
    if text.is_empty() {
        return;
    }
    let base = text.as_bytes();
    let base_ptr = base.as_ptr() as usize;
    for_each_piece(
        text,
        cfg.pretokenizer,
        cfg.split_digits,
        cfg.split_punctuation,
        |piece| {
            if piece.is_empty() || piece.len() > 256 {
                return;
            }
            let off = (piece.as_ptr() as usize) - base_ptr;
            *acc.entry(&base[off..off + piece.len()]).or_insert(0) += 1;
        },
    );
}

fn count_superbpe_chunks(text: &str, cfg: TokenizerConfig, acc: &mut FastMap<String, u64>) {
    if text.is_empty() {
        return;
    }
    let norm = normalize_text(text, cfg.normalizer, cfg.lowercase);
    let seg = norm.as_ref();
    let owned = (cfg.add_prefix_space && !seg.starts_with(' ')).then(|| format!(" {seg}"));
    let target = owned.as_deref().unwrap_or(seg);
    for line in target.split_inclusive('\n') {
        let mut start = 0;
        while start < line.len() {
            let mut end = (start + 256).min(line.len());
            while end < line.len() && !line.is_char_boundary(end) {
                end += 1;
            }
            // Match inference boundaries (PreTokenizerMode::None + configured digit/punct isolation).
            for_each_piece(
                &line[start..end],
                PreTokenizerMode::None,
                cfg.split_digits,
                cfg.split_punctuation,
                |piece| {
                    if let Ok(s) = std::str::from_utf8(piece)
                        && !s.is_empty()
                    {
                        if let Some(cnt) = acc.get_mut(s) {
                            *cnt += 1;
                        } else {
                            acc.insert(s.to_owned(), 1);
                        }
                    }
                },
            );
            start = end;
        }
    }
}

fn push_pair_word(pair_words: &mut FastMap<u64, Vec<u32>>, pk: u64, w_idx: u32) {
    let list = pair_words.entry(pk).or_default();
    if list.last().copied() != Some(w_idx) {
        list.push(w_idx);
    }
}

/// Runs incremental delta-only BPE merges on `words` up to `target_merges` new tokens.
fn run_bpe_merges(
    mut words: Vec<WordEntry>,
    vocab: &mut Vec<(Vec<u8>, u32)>,
    id_bytes: &mut Vec<Vec<u8>>,
    merges: &mut Vec<(u32, u32, u32)>,
    target_merges: usize,
    min_frequency: u64,
) {
    let min_freq = min_frequency.clamp(1, i64::MAX as u64) as i64;
    let cap = (words.len() * 2).max(16_384);
    let mut pair_counts: FastMap<u64, i64> =
        FastMap::with_capacity_and_hasher(cap, Default::default());
    let mut pair_words: FastMap<u64, Vec<u32>> =
        FastMap::with_capacity_and_hasher(cap, Default::default());

    for (w_idx, w) in words.iter().enumerate() {
        for win in w.ids.windows(2) {
            let pk = pair_key(win[0], win[1]);
            *pair_counts.entry(pk).or_insert(0) += w.count;
            push_pair_word(&mut pair_words, pk, w_idx as u32);
        }
    }

    let mut heap: BinaryHeap<(i64, Reverse<u64>)> = BinaryHeap::with_capacity(pair_counts.len());
    for (&pk, &cnt) in &pair_counts {
        if cnt >= min_freq {
            heap.push((cnt, Reverse(pk)));
        }
    }

    let mut touched_pairs: Vec<u64> = Vec::with_capacity(64);
    for _ in 0..target_merges {
        let mut chosen: Option<u64> = None;
        while let Some((cnt, Reverse(pk))) = heap.pop() {
            let cur = pair_counts.get(&pk).copied().unwrap_or(0);
            if cur != cnt {
                continue;
            }
            if cur < min_freq {
                break;
            }
            chosen = Some(pk);
            break;
        }
        let Some(best_pk) = chosen else {
            break;
        };

        let left = (best_pk >> 32) as u32;
        let right = best_pk as u32;
        let new_id = id_bytes.len() as u32;
        let mut combined =
            Vec::with_capacity(id_bytes[left as usize].len() + id_bytes[right as usize].len());
        combined.extend_from_slice(&id_bytes[left as usize]);
        combined.extend_from_slice(&id_bytes[right as usize]);
        vocab.push((combined.clone(), new_id));
        id_bytes.push(combined);
        merges.push((left, right, new_id));

        pair_counts.insert(best_pk, 0);
        let Some(mut affected) = pair_words.remove(&best_pk) else {
            continue;
        };
        if affected.len() > 1 {
            affected.sort_unstable();
            affected.dedup();
        }
        touched_pairs.clear();

        // Delta-only neighbor update: only touch boundary pairs adjacent to merged positions.
        for w_idx in affected {
            let w = &mut words[w_idx as usize];
            let n = w.ids.len();
            if n < 2 {
                continue;
            }
            let c = w.count;
            let (mut r, mut wr) = (0usize, 0usize);
            let mut prev_merged = false;

            while r < n {
                if r + 1 < n && w.ids[r] == left && w.ids[r + 1] == right {
                    if wr > 0 {
                        let prev = w.ids[wr - 1];
                        if !prev_merged {
                            let old_pk = pair_key(prev, left);
                            if old_pk != best_pk {
                                *pair_counts.entry(old_pk).or_insert(0) -= c;
                                touched_pairs.push(old_pk);
                            }
                        }
                        let new_pk = pair_key(prev, new_id);
                        *pair_counts.entry(new_pk).or_insert(0) += c;
                        push_pair_word(&mut pair_words, new_pk, w_idx);
                        touched_pairs.push(new_pk);
                    }
                    if r + 2 < n {
                        let next = w.ids[r + 2];
                        let old_pk = pair_key(right, next);
                        if old_pk != best_pk {
                            *pair_counts.entry(old_pk).or_insert(0) -= c;
                            touched_pairs.push(old_pk);
                        }
                    }
                    w.ids[wr] = new_id;
                    wr += 1;
                    r += 2;
                    prev_merged = true;
                } else {
                    let cur = w.ids[r];
                    if prev_merged {
                        let prev = w.ids[wr - 1];
                        let new_pk = pair_key(prev, cur);
                        *pair_counts.entry(new_pk).or_insert(0) += c;
                        push_pair_word(&mut pair_words, new_pk, w_idx);
                        touched_pairs.push(new_pk);
                    }
                    w.ids[wr] = cur;
                    wr += 1;
                    r += 1;
                    prev_merged = false;
                }
            }
            w.ids.truncate(wr);
        }

        if touched_pairs.len() > 1 {
            touched_pairs.sort_unstable();
            touched_pairs.dedup();
        }
        for &pk in &touched_pairs {
            let cnt = pair_counts.get(&pk).copied().unwrap_or(0);
            if cnt >= min_freq {
                heap.push((cnt, Reverse(pk)));
            }
        }
    }
}

fn build_trained_tokenizer(
    words_stage1: Vec<WordEntry>,
    superbpe_chunks: Option<FastMap<String, u64>>,
    vocab_size: usize,
    min_frequency: u64,
    special_tokens: Vec<String>,
    cfg: TokenizerConfig,
    superbpe_transition_vocab: Option<usize>,
) -> Result<FastBPETokenizer> {
    let min_vocab = 256 + special_tokens.len();
    if vocab_size < min_vocab {
        return Err(DataLoaderError::InvalidConfig(format!(
            "vocab_size ({vocab_size}) must be at least 256 + len(special_tokens) ({min_vocab})"
        )));
    }
    let total_merges = vocab_size - min_vocab;
    let stage1_merges = match superbpe_transition_vocab {
        Some(t) if t >= 256 && t <= vocab_size - special_tokens.len() => t - 256,
        Some(t) => {
            return Err(DataLoaderError::InvalidConfig(format!(
                "superbpe_transition_vocab ({t}) must be in [256, {}]",
                vocab_size - special_tokens.len()
            )));
        }
        None => total_merges,
    };

    let mut vocab: Vec<(Vec<u8>, u32)> = (0u32..256u32).map(|b| (vec![b as u8], b)).collect();
    let mut id_bytes: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
    let mut merges: Vec<(u32, u32, u32)> = Vec::with_capacity(total_merges);

    run_bpe_merges(
        words_stage1,
        &mut vocab,
        &mut id_bytes,
        &mut merges,
        stage1_merges,
        min_frequency,
    );

    let mut final_cfg = cfg;
    if let (Some(_), Some(chunks)) = (superbpe_transition_vocab, superbpe_chunks) {
        let stage2_merges = total_merges.saturating_sub(merges.len());
        if stage2_merges > 0 && !chunks.is_empty() {
            let mut s1_cfg = cfg;
            s1_cfg.add_prefix_space = false;
            let stage1_tok =
                FastBPETokenizer::from_parts(vocab.clone(), merges.clone(), Vec::new(), s1_cfg)?;
            let chunk_vec: Vec<(String, u64)> = chunks.into_iter().collect();
            let words_stage2: Vec<WordEntry> = chunk_vec
                .par_iter()
                .filter_map(|(chunk, count)| {
                    let mut ids = Vec::with_capacity(chunk.len() / 2);
                    stage1_tok.encode_into(chunk, &mut ids);
                    (ids.len() >= 2).then_some(WordEntry {
                        ids,
                        count: *count as i64,
                    })
                })
                .collect();
            run_bpe_merges(
                words_stage2,
                &mut vocab,
                &mut id_bytes,
                &mut merges,
                stage2_merges,
                min_frequency,
            );
            // SuperBPE inference disables whitespace pre-splitting so superwords merge across spaces.
            final_cfg.pretokenizer = PreTokenizerMode::None;
        }
    }

    let mut specials_with_ids = Vec::with_capacity(special_tokens.len());
    for st in special_tokens {
        let id = id_bytes.len() as u32;
        id_bytes.push(st.as_bytes().to_vec());
        specials_with_ids.push((st, id));
    }
    FastBPETokenizer::from_parts(vocab, merges, specials_with_ids, final_cfg)
}

fn fold_chunks<K, F>(n: usize, cap: usize, f: F) -> FastMap<K, u64>
where
    K: Eq + std::hash::Hash + Send,
    F: Fn(usize, &mut FastMap<K, u64>) + Sync,
{
    let threads = rayon::current_num_threads().max(1);
    let chunk_size = n.div_ceil(threads).max(64);
    let maps: Vec<FastMap<K, u64>> = (0..n.div_ceil(chunk_size))
        .into_par_iter()
        .map(|c| {
            let (s, e) = (c * chunk_size, ((c + 1) * chunk_size).min(n));
            let mut acc = FastMap::with_capacity_and_hasher(cap, Default::default());
            for i in s..e {
                f(i, &mut acc);
            }
            acc
        })
        .collect();
    let mut iter = maps.into_iter();
    let mut merged = iter.next().unwrap_or_default();
    for m in iter {
        for (k, v) in m {
            *merged.entry(k).or_insert(0) += v;
        }
    }
    merged
}

pub fn train_bpe_corpus<'a, F>(
    n: usize,
    get: F,
    vocab_size: usize,
    min_frequency: u64,
    special_tokens: Vec<String>,
    cfg: TokenizerConfig,
    superbpe_transition_vocab: Option<usize>,
) -> Result<FastBPETokenizer>
where
    F: Fn(usize) -> Option<&'a str> + Sync,
{
    let words = if is_borrowed_piece_fast_path(cfg) {
        fold_chunks(n, 4096, |i, acc| {
            if let Some(t) = get(i) {
                count_pieces_borrowed(t, cfg, acc);
            }
        })
        .into_iter()
        .filter(|(p, _)| p.len() >= 2)
        .map(|(p, c)| WordEntry {
            ids: p.iter().map(|&b| b as u32).collect(),
            count: c as i64,
        })
        .collect()
    } else {
        fold_chunks(n, 4096, |i, acc| {
            if let Some(t) = get(i) {
                count_pieces_owned(t, cfg, acc);
            }
        })
        .into_iter()
        .filter(|(p, _)| p.len() >= 2)
        .map(|(p, c)| WordEntry {
            ids: p.into_iter().map(|b| b as u32).collect(),
            count: c as i64,
        })
        .collect()
    };
    let chunks = superbpe_transition_vocab.map(|_| {
        fold_chunks(n, 2048, |i, acc| {
            if let Some(t) = get(i) {
                count_superbpe_chunks(t, cfg, acc);
            }
        })
    });
    build_trained_tokenizer(
        words,
        chunks,
        vocab_size,
        min_frequency,
        special_tokens,
        cfg,
        superbpe_transition_vocab,
    )
}
