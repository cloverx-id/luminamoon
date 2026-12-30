use std::cmp::Reverse;
use std::collections::BinaryHeap;

use hashbrown::HashMap;
use rayon::prelude::*;
use serde_json::json;

use crate::bpe_cache::{FastMap, TokenizerConfig, pair_key};
use crate::bpe_norm::{NormalizerMode, normalize_text};
use crate::bpe_pretok::{PreTokenizerMode, bytes_to_gpt2_token, for_each_piece};
use crate::bpe_tokenizer::FastBPETokenizer;
use crate::error::{DataLoaderError, Result};
use crate::string_tensor::StringTensor;

struct WordEntry {
    ids: Vec<u32>,
    count: i64,
}

fn count_pieces_in_text(text: &str, cfg: TokenizerConfig, acc: &mut HashMap<Vec<u8>, u64>) {
    if text.is_empty() {
        return;
    }
    let norm = normalize_text(text, cfg.normalizer, cfg.lowercase);
    let seg = norm.as_ref();
    let mut record = |piece: &[u8]| {
        if piece.is_empty() || piece.len() > 256 {
            return;
        }
        if let Some(cnt) = acc.get_mut(piece) {
            *cnt += 1;
        } else {
            acc.insert(piece.to_vec(), 1);
        }
    };
    if cfg.add_prefix_space && !seg.starts_with(' ') {
        let mut prefixed = String::with_capacity(seg.len() + 1);
        prefixed.push(' ');
        prefixed.push_str(seg);
        for_each_piece(
            &prefixed,
            cfg.pretokenizer,
            cfg.split_digits,
            cfg.split_punctuation,
            &mut record,
        );
    } else {
        for_each_piece(
            seg,
            cfg.pretokenizer,
            cfg.split_digits,
            cfg.split_punctuation,
            &mut record,
        );
    }
}

type TrainedBpeParts = (
    FastBPETokenizer,
    Vec<(Vec<u8>, u32)>,
    Vec<(u32, u32, u32)>,
    Vec<(String, u32)>,
);

fn train_from_piece_counts(
    piece_counts: HashMap<Vec<u8>, u64>,
    vocab_size: usize,
    min_frequency: u64,
    special_tokens: Vec<String>,
    cfg: TokenizerConfig,
) -> Result<TrainedBpeParts> {
    let min_vocab = 256 + special_tokens.len();
    if vocab_size < min_vocab {
        return Err(DataLoaderError::InvalidConfig(format!(
            "vocab_size ({vocab_size}) must be at least 256 + len(special_tokens) ({min_vocab})"
        )));
    }
    let num_merges = vocab_size - min_vocab;

    // Base 256-byte alphabet: IDs 0..256.
    let mut vocab: Vec<(Vec<u8>, u32)> = (0u32..256u32).map(|b| (vec![b as u8], b)).collect();
    let mut id_bytes: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();

    let mut words: Vec<WordEntry> = Vec::with_capacity(piece_counts.len());
    for (piece, count) in piece_counts {
        if piece.len() < 2 {
            continue;
        }
        let ids: Vec<u32> = piece.into_iter().map(|b| b as u32).collect();
        words.push(WordEntry {
            ids,
            count: count as i64,
        });
    }

    let mut pair_counts: FastMap<u64, i64> =
        FastMap::with_capacity_and_hasher(16_384, Default::default());
    let mut pair_words: FastMap<u64, Vec<usize>> =
        FastMap::with_capacity_and_hasher(16_384, Default::default());

    for (w_idx, w) in words.iter().enumerate() {
        for win in w.ids.windows(2) {
            let pk = pair_key(win[0], win[1]);
            *pair_counts.entry(pk).or_insert(0) += w.count;
            pair_words.entry(pk).or_default().push(w_idx);
        }
    }

    let mut heap: BinaryHeap<(i64, Reverse<u64>)> = BinaryHeap::with_capacity(pair_counts.len());
    for (&pk, &cnt) in &pair_counts {
        if cnt >= min_frequency as i64 {
            heap.push((cnt, Reverse(pk)));
        }
    }

    let mut merges: Vec<(u32, u32, u32)> = Vec::with_capacity(num_merges);
    let mut touched_pairs: Vec<u64> = Vec::with_capacity(64);

    for _ in 0..num_merges {
        // Pop highest-frequency non-stale pair from max-heap.
        let mut chosen: Option<(u64, i64)> = None;
        while let Some((cnt, Reverse(pk))) = heap.pop() {
            let cur = pair_counts.get(&pk).copied().unwrap_or(0);
            if cur != cnt {
                continue;
            }
            if cur < min_frequency as i64 {
                break;
            }
            chosen = Some((pk, cur));
            break;
        }
        let Some((best_pk, _)) = chosen else {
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
        affected.sort_unstable();
        affected.dedup();
        touched_pairs.clear();

        for w_idx in affected {
            let w = &mut words[w_idx];
            if w.ids.len() < 2 {
                continue;
            }
            let mut has_pair = false;
            for i in 0..(w.ids.len() - 1) {
                if w.ids[i] == left && w.ids[i + 1] == right {
                    has_pair = true;
                    break;
                }
            }
            if !has_pair {
                continue;
            }

            // Subtract old adjacent pairs for this word.
            for win in w.ids.windows(2) {
                let pk = pair_key(win[0], win[1]);
                if pk != best_pk {
                    *pair_counts.entry(pk).or_insert(0) -= w.count;
                    touched_pairs.push(pk);
                }
            }

            // Merge all non-overlapping occurrences of (left, right) -> new_id in place.
            let (mut r, mut wr, n) = (0, 0, w.ids.len());
            while r < n {
                if r + 1 < n && w.ids[r] == left && w.ids[r + 1] == right {
                    w.ids[wr] = new_id;
                    r += 2;
                } else {
                    w.ids[wr] = w.ids[r];
                    r += 1;
                }
                wr += 1;
            }
            w.ids.truncate(wr);

            // Add new adjacent pairs for this word.
            for win in w.ids.windows(2) {
                let pk = pair_key(win[0], win[1]);
                *pair_counts.entry(pk).or_insert(0) += w.count;
                pair_words.entry(pk).or_default().push(w_idx);
                touched_pairs.push(pk);
            }
        }

        touched_pairs.sort_unstable();
        touched_pairs.dedup();
        for &pk in &touched_pairs {
            let cnt = pair_counts.get(&pk).copied().unwrap_or(0);
            if cnt >= min_frequency as i64 {
                heap.push((cnt, Reverse(pk)));
            }
        }
    }

    let mut specials_with_ids = Vec::with_capacity(special_tokens.len());
    for st in special_tokens {
        let id = id_bytes.len() as u32;
        id_bytes.push(st.as_bytes().to_vec());
        specials_with_ids.push((st, id));
    }

    let tok = FastBPETokenizer::from_parts(
        vocab.clone(),
        merges.clone(),
        specials_with_ids.clone(),
        cfg,
    )?;
    Ok((tok, vocab, merges, specials_with_ids))
}

/// Trains a Byte-Level BPE [`FastBPETokenizer`] in parallel from a slice of strings.
pub fn train_bpe_from_texts(
    texts: &[&str],
    vocab_size: usize,
    min_frequency: u64,
    special_tokens: Vec<String>,
    cfg: TokenizerConfig,
) -> Result<FastBPETokenizer> {
    let counts = texts
        .par_iter()
        .fold(HashMap::new, |mut acc, &text| {
            count_pieces_in_text(text, cfg, &mut acc);
            acc
        })
        .reduce(HashMap::new, |mut a, b| {
            for (k, v) in b {
                *a.entry(k).or_insert(0) += v;
            }
            a
        });
    let (tok, _, _, _) =
        train_from_piece_counts(counts, vocab_size, min_frequency, special_tokens, cfg)?;
    Ok(tok)
}

/// Trains a Byte-Level BPE [`FastBPETokenizer`] directly from a [`StringTensor`] in parallel.
pub fn train_bpe_from_string_tensor(
    st: &StringTensor,
    vocab_size: usize,
    min_frequency: u64,
    special_tokens: Vec<String>,
    cfg: TokenizerConfig,
) -> Result<FastBPETokenizer> {
    let counts = (0..st.len())
        .into_par_iter()
        .fold(HashMap::new, |mut acc, i| {
            if let Some(s) = st.get(i) {
                count_pieces_in_text(s, cfg, &mut acc);
            }
            acc
        })
        .reduce(HashMap::new, |mut a, b| {
            for (k, v) in b {
                *a.entry(k).or_insert(0) += v;
            }
            a
        });
    let (tok, _, _, _) =
        train_from_piece_counts(counts, vocab_size, min_frequency, special_tokens, cfg)?;
    Ok(tok)
}

/// Serializes a tokenizer's vocabulary, merges, specials, and config into Hugging Face `tokenizer.json`.
pub fn export_hf_tokenizer_json(
    vocab_bytes: &[Vec<u8>],
    merges: &[(u32, u32, u32)],
    special_tokens: &[(String, u32)],
    cfg: TokenizerConfig,
) -> Result<String> {
    let special_id_set: hashbrown::HashSet<u32> =
        special_tokens.iter().map(|(_, id)| *id).collect();
    let mut vocab_map = serde_json::Map::with_capacity(vocab_bytes.len());
    for (id, raw) in vocab_bytes.iter().enumerate() {
        if !raw.is_empty() && !special_id_set.contains(&(id as u32)) {
            vocab_map.insert(bytes_to_gpt2_token(raw), json!(id));
        }
    }
    for (st, id) in special_tokens {
        vocab_map.insert(st.clone(), json!(id));
    }

    let merge_list: Vec<serde_json::Value> = merges
        .iter()
        .filter_map(|&(l, r, _)| {
            let lb = vocab_bytes.get(l as usize)?;
            let rb = vocab_bytes.get(r as usize)?;
            Some(json!([bytes_to_gpt2_token(lb), bytes_to_gpt2_token(rb)]))
        })
        .collect();

    let added_tokens: Vec<serde_json::Value> = special_tokens
        .iter()
        .map(|(content, id)| {
            json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();

    let normalizer = match (cfg.normalizer, cfg.lowercase) {
        (NormalizerMode::None, false) => serde_json::Value::Null,
        (mode, lower) => {
            let mut norms = Vec::new();
            match mode {
                NormalizerMode::Nfc => norms.push(json!({"type": "NFC"})),
                NormalizerMode::Nfkc => norms.push(json!({"type": "NFKC"})),
                NormalizerMode::Nfd => norms.push(json!({"type": "NFD"})),
                NormalizerMode::Nfkd => norms.push(json!({"type": "NFKD"})),
                NormalizerMode::None => {}
            }
            if lower {
                norms.push(json!({"type": "Lowercase"}));
            }
            if norms.len() == 1 {
                norms.into_iter().next().unwrap()
            } else {
                json!({"type": "Sequence", "normalizers": norms})
            }
        }
    };

    let mut pretoks = Vec::new();
    if cfg.pretokenizer == PreTokenizerMode::Digit3 {
        pretoks.push(json!({
            "type": "Split",
            "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
            "behavior": "Isolated",
            "invert": false
        }));
    }
    if cfg.split_digits {
        pretoks.push(json!({"type": "Digits", "individual_digits": true}));
    }
    if cfg.split_punctuation {
        pretoks.push(json!({"type": "Punctuation", "behavior": "Isolated"}));
    }
    pretoks.push(json!({
        "type": "ByteLevel",
        "add_prefix_space": cfg.add_prefix_space,
        "trim_offsets": true,
        "use_regex": cfg.pretokenizer != PreTokenizerMode::None
    }));
    let pre_tokenizer = if pretoks.len() == 1 {
        pretoks.into_iter().next().unwrap()
    } else {
        json!({"type": "Sequence", "pretokenizers": pretoks})
    };

    let doc = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": normalizer,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": cfg.add_prefix_space, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": cfg.byte_fallback,
            "vocab": vocab_map,
            "merges": merge_list
        }
    });
    serde_json::to_string_pretty(&doc).map_err(|e| {
        DataLoaderError::InvalidConfig(format!("Failed to serialize tokenizer JSON: {e}"))
    })
}
