use std::fs;

use hashbrown::HashMap;

use crate::bpe_cache::TokenizerConfig;
use crate::bpe_norm::normalize_text;
use crate::bpe_pretok::for_each_piece;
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

    // Reconstruct all valid lower-rank prefix/suffix splits with identical priority `*rank`
    // so merge order matches OpenAI tiktoken `_byte_pair_merge` exactly.
    let mut ranked_merges: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(entries.len() * 2);
    for (raw, rank) in &entries {
        if raw.len() < 2 {
            continue;
        }
        for split in 1..raw.len() {
            if let (Some(&lr), Some(&rr)) = (
                bytes_to_rank.get(&raw[..split]),
                bytes_to_rank.get(&raw[split..]),
            ) && lr < *rank
                && rr < *rank
            {
                ranked_merges.push((lr, rr, *rank, *rank));
            }
        }
    }

    FastBPETokenizer::from_parts_ranked(entries, ranked_merges, special_tokens, cfg)
}

/// Encodes `text` and returns `(token_ids, byte_offsets)` over the normalized UTF-8 stream.
pub fn encode_with_offsets(tok: &FastBPETokenizer, text: &str) -> (Vec<u32>, Vec<(usize, usize)>) {
    let mut ids = Vec::with_capacity((text.len() / 4).max(8));
    let mut offsets = Vec::with_capacity((text.len() / 4).max(8));
    let cfg = tok.config();
    if let Some(bos) = cfg.bos_id {
        ids.push(bos);
        offsets.push((0, 0));
    }

    let specials = tok.special_tokens_slice();
    let mut cursor = 0usize;
    let mut norm_cursor = 0usize;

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
            let norm = normalize_text(seg, cfg.normalizer, cfg.lowercase);
            let prefixed;
            let effective: &str = if cfg.add_prefix_space && !norm.starts_with(' ') {
                prefixed = format!(" {norm}");
                &prefixed
            } else {
                &norm
            };
            let eff_base = effective.as_ptr() as usize;
            for_each_piece(
                effective,
                cfg.pretokenizer,
                cfg.split_digits,
                cfg.split_punctuation,
                |piece| {
                    let piece_rel = (piece.as_ptr() as usize).saturating_sub(eff_base);
                    let piece_start = norm_cursor + piece_rel;
                    let mut local_ids = Vec::new();
                    tok.encode_piece_standalone(piece, &mut local_ids);
                    let mut byte_pos = piece_start;
                    for tid in local_ids {
                        let rel = byte_pos - piece_start;
                        let tok_bytes = tok.token_bytes_pub(tid);
                        let tlen = if Some(tid) == cfg.unk_id
                            && piece.get(rel..rel + tok_bytes.len()) != Some(tok_bytes)
                        {
                            1
                        } else {
                            tok_bytes.len()
                        };
                        let end = (byte_pos + tlen).min(piece_start + piece.len());
                        ids.push(tid);
                        offsets.push((byte_pos, end));
                        byte_pos = end;
                    }
                },
            );
            norm_cursor += effective.len();
        }
        if let Some((s, e, sid)) = special_hit {
            let sp_len = e - s;
            ids.push(sid);
            offsets.push((norm_cursor, norm_cursor + sp_len));
            norm_cursor += sp_len;
            cursor = e;
        } else {
            break;
        }
    }

    if let Some(eos) = cfg.eos_id {
        ids.push(eos);
        offsets.push((norm_cursor, norm_cursor));
    }
    (ids, offsets)
}
