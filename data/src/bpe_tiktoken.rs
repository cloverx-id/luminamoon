use std::fs;

use hashbrown::HashMap;
use serde_json::json;

use crate::bpe_cache::TokenizerConfig;
use crate::bpe_norm::NormalizerMode;
use crate::bpe_pretok::{PreTokenizerMode, bytes_to_gpt2_token, for_each_piece};
use crate::bpe_tokenizer::FastBPETokenizer;
use crate::error::{DataLoaderError, Result};

/// Minimal zero-dependency RFC 4648 standard base64 decoder for `.tiktoken` vocabulary lines.
fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;

    for &b in bytes {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            _ => {
                return Err(DataLoaderError::InvalidConfig(format!(
                    "Invalid base64 byte 0x{b:02X} in .tiktoken file"
                )));
            }
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    Ok(out)
}

/// Parses a `.tiktoken` rank file from disk into a [`FastBPETokenizer`].
pub fn from_tiktoken_file(
    path: &str,
    special_tokens: Vec<(String, u32)>,
    cfg: TokenizerConfig,
) -> Result<FastBPETokenizer> {
    let content = fs::read_to_string(path).map_err(|e| {
        DataLoaderError::InvalidConfig(format!("Failed to read .tiktoken file '{path}': {e}"))
    })?;
    from_tiktoken_str(&content, special_tokens, cfg)
}

/// Parses `.tiktoken` rank lines (`<base64_bytes> <rank>`) and reconstructs ranked BPE merges.
pub fn from_tiktoken_str(
    content: &str,
    special_tokens: Vec<(String, u32)>,
    cfg: TokenizerConfig,
) -> Result<FastBPETokenizer> {
    let mut entries: Vec<(Vec<u8>, u32)> = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let b64 = parts.next().ok_or_else(|| {
            DataLoaderError::InvalidConfig(
                "Malformed .tiktoken line: missing base64 token".to_owned(),
            )
        })?;
        let rank_str = parts.next().ok_or_else(|| {
            DataLoaderError::InvalidConfig("Malformed .tiktoken line: missing rank".to_owned())
        })?;
        let rank: u32 = rank_str.parse().map_err(|e| {
            DataLoaderError::InvalidConfig(format!("Invalid .tiktoken rank '{rank_str}': {e}"))
        })?;
        entries.push((decode_base64(b64)?, rank));
    }

    entries.sort_by_key(|&(_, rank)| rank);
    let mut bytes_to_rank: HashMap<Vec<u8>, u32> = HashMap::with_capacity(entries.len());
    for (raw, rank) in &entries {
        bytes_to_rank.insert(raw.clone(), *rank);
    }

    // Reconstruct BPE merges in rank order from valid lower-rank prefix/suffix splits.
    let mut merges: Vec<(u32, u32, u32)> = Vec::with_capacity(entries.len());
    for (raw, rank) in &entries {
        if raw.len() < 2 {
            continue;
        }
        let mut best_split: Option<(u32, u32, u32)> = None;
        for split in 1..raw.len() {
            if let (Some(&lr), Some(&rr)) = (
                bytes_to_rank.get(&raw[..split]),
                bytes_to_rank.get(&raw[split..]),
            ) && lr < *rank
                && rr < *rank
            {
                let max_child = lr.max(rr);
                if best_split.is_none_or(|(best_m, _, _)| max_child < best_m) {
                    best_split = Some((max_child, lr, rr));
                }
            }
        }
        if let Some((_, lr, rr)) = best_split {
            merges.push((lr, rr, *rank));
        }
    }

    FastBPETokenizer::from_parts(entries, merges, special_tokens, cfg)
}

/// Encodes `text` and returns `(token_ids, byte_offsets)` where each offset is `(start_byte, end_byte)`
/// into the input UTF-8 string.
pub fn encode_with_offsets(tok: &FastBPETokenizer, text: &str) -> (Vec<u32>, Vec<(usize, usize)>) {
    let mut ids = Vec::with_capacity((text.len() / 4).max(8));
    let mut offsets = Vec::with_capacity((text.len() / 4).max(8));
    if let Some(bos) = tok.config().bos_id {
        ids.push(bos);
        offsets.push((0, 0));
    }

    let base_ptr = text.as_ptr() as usize;
    let specials = tok.special_tokens_slice();
    let cfg = tok.config();
    let mut cursor = 0;

    while cursor < text.len() {
        let mut next_match: Option<(usize, usize, u32)> = None;
        for (st, sid) in specials {
            if let Some(rel) = text[cursor..].find(st.as_str()) {
                let pos = cursor + rel;
                if next_match.is_none_or(|(best_pos, _, _)| pos < best_pos) {
                    next_match = Some((pos, st.len(), *sid));
                }
            }
        }
        let (seg_end, special_hit) = match next_match {
            Some((pos, len, sid)) => (pos, Some((pos, pos + len, sid))),
            None => (text.len(), None),
        };
        if seg_end > cursor {
            let seg = &text[cursor..seg_end];
            for_each_piece(
                seg,
                cfg.pretokenizer,
                cfg.split_digits,
                cfg.split_punctuation,
                |piece| {
                    let piece_start = (piece.as_ptr() as usize).saturating_sub(base_ptr);
                    let mut local_ids = Vec::new();
                    tok.encode_piece_standalone(piece, &mut local_ids);
                    let mut byte_pos = piece_start;
                    for tid in local_ids {
                        let tlen = tok.token_byte_len(tid);
                        let end = (byte_pos + tlen).min(piece_start + piece.len());
                        ids.push(tid);
                        offsets.push((byte_pos, end));
                        byte_pos = end;
                    }
                },
            );
        }
        if let Some((s, e, sid)) = special_hit {
            ids.push(sid);
            offsets.push((s, e));
            cursor = e;
        } else {
            break;
        }
    }

    if let Some(eos) = cfg.eos_id {
        ids.push(eos);
        offsets.push((text.len(), text.len()));
    }
    (ids, offsets)
}

/// Serializes a tokenizer's vocabulary, merges, specials, and config into Hugging Face `tokenizer.json`.
pub fn export_hf_tokenizer_json(
    vocab_bytes: &[Vec<u8>],
    merges: &[(u32, u32, u32)],
    special_tokens: &[(String, u32)],
    cfg: TokenizerConfig,
) -> Result<String> {
    let mut vocab_map = serde_json::Map::with_capacity(vocab_bytes.len());
    for (id, raw) in vocab_bytes.iter().enumerate() {
        if !raw.is_empty() {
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
                "id": id, "content": content, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true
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
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added_tokens, "normalizer": normalizer,
        "pre_tokenizer": pre_tokenizer, "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": cfg.add_prefix_space, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": "", "end_of_word_suffix": "",
            "fuse_unk": false, "byte_fallback": false,
            "vocab": vocab_map, "merges": merge_list
        }
    });
    serde_json::to_string(&doc).map_err(|e| {
        DataLoaderError::InvalidConfig(format!("Failed to serialize tokenizer JSON: {e}"))
    })
}
