//! Hugging Face `tokenizer.json` (`model.type == "Unigram"`) I/O and
//! SentencePiece whitespace / metaspace / digit normalization helpers.

use std::borrow::Cow;
use std::collections::HashMap;

use serde_json::{Value, json};

use crate::error::{DataLoaderError, Result};
use crate::unigram_proto::{
    METASPACE, ParsedUnigramModel, PieceType, UnigramConfig, UnigramPiece, parse_hex_byte_piece,
};

/// Parses a Hugging Face `tokenizer.json` with `model.type == "Unigram"`.
pub fn parse_hf_unigram_json(json_str: &str) -> Result<ParsedUnigramModel> {
    let root: Value = serde_json::from_str(json_str)
        .map_err(|e| DataLoaderError::InvalidConfig(format!("Invalid tokenizer JSON: {e}")))?;
    let model = root
        .get("model")
        .ok_or_else(|| DataLoaderError::InvalidConfig("Missing 'model' object in JSON".into()))?;
    if let Some(mtype) = model.get("type").and_then(Value::as_str)
        && mtype != "Unigram"
    {
        return Err(DataLoaderError::InvalidConfig(format!(
            "Expected model.type='Unigram', got '{mtype}'"
        )));
    }
    let raw_vocab = model
        .get("vocab")
        .and_then(Value::as_array)
        .ok_or_else(|| DataLoaderError::InvalidConfig("Missing model.vocab array".into()))?;

    let mut special_map: HashMap<u32, bool> = HashMap::new();
    if let Some(added) = root.get("added_tokens").and_then(Value::as_array) {
        for item in added {
            if let Some(id) = item.get("id").and_then(Value::as_u64) {
                let is_sp = item
                    .get("special")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                special_map.insert(id as u32, is_sp);
            }
        }
    }

    let unk_id = match model.get("unk_id") {
        Some(v) if !v.is_null() => {
            let raw = v.as_u64().ok_or_else(|| {
                DataLoaderError::InvalidConfig("model.unk_id must be a non-negative integer".into())
            })?;
            let id = u32::try_from(raw).map_err(|_| {
                DataLoaderError::InvalidConfig(format!("model.unk_id {raw} out of u32 range"))
            })?;
            if (id as usize) >= raw_vocab.len() {
                return Err(DataLoaderError::InvalidConfig(format!(
                    "model.unk_id {id} out of range for vocab size {}",
                    raw_vocab.len()
                )));
            }
            Some(id)
        }
        _ => None,
    };
    let mut byte_fallback = model
        .get("byte_fallback")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let mut pieces = Vec::with_capacity(raw_vocab.len());
    let mut hex_count = 0usize;
    for (idx, entry) in raw_vocab.iter().enumerate() {
        let arr = entry
            .as_array()
            .filter(|a| a.len() >= 2)
            .ok_or_else(|| DataLoaderError::InvalidConfig("Invalid Unigram vocab entry".into()))?;
        let piece = arr[0]
            .as_str()
            .ok_or_else(|| DataLoaderError::InvalidConfig("Vocab piece must be string".into()))?
            .to_owned();
        let score = arr[1]
            .as_f64()
            .ok_or_else(|| DataLoaderError::InvalidConfig("Vocab score must be number".into()))?;
        let id = idx as u32;
        let kind = if unk_id == Some(id) {
            PieceType::Unknown
        } else if parse_hex_byte_piece(&piece).is_some() {
            hex_count += 1;
            PieceType::Byte
        } else if special_map.get(&id).copied().unwrap_or(false) {
            PieceType::Control
        } else {
            PieceType::Normal
        };
        pieces.push(UnigramPiece { piece, score, kind });
    }
    if hex_count == 256 {
        byte_fallback = true;
    }

    let mut add_dummy_prefix = true;
    let mut escape_whitespaces = true;
    let mut split_digits = false;
    if let Some(pretok) = root.get("pre_tokenizer") {
        let pretok_str = pretok.to_string();
        if pretok_str.contains("\"Metaspace\"") {
            escape_whitespaces = true;
            if pretok_str.contains("\"never\"") {
                add_dummy_prefix = false;
            }
        } else {
            escape_whitespaces = false;
            add_dummy_prefix = false;
        }
        if pretok_str.contains("\"Digits\"") {
            split_digits = true;
        }
    }

    let cfg = UnigramConfig {
        add_dummy_prefix,
        remove_extra_whitespaces: false,
        escape_whitespaces,
        lowercase: false,
        byte_fallback,
        split_digits,
        unk_id,
        bos_id: None,
        eos_id: None,
        pad_id: None,
    };
    Ok(ParsedUnigramModel { pieces, cfg })
}

/// Serializes pieces and config into a Hugging Face `tokenizer.json` string (`model.type = "Unigram"`).
pub fn export_hf_unigram_json(pieces: &[UnigramPiece], cfg: UnigramConfig) -> Result<String> {
    let vocab: Vec<Value> = pieces
        .iter()
        .map(|p| json!([p.piece, if p.score.is_finite() { p.score } else { 0.0 }]))
        .collect();
    let added_tokens: Vec<Value> = pieces
        .iter()
        .enumerate()
        .filter(|(_, p)| matches!(p.kind, PieceType::Unknown | PieceType::Control))
        .map(|(id, p)| {
            json!({
                "id": id,
                "content": p.piece,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
    let prepend = if cfg.add_dummy_prefix {
        "always"
    } else {
        "never"
    };
    let pretok = match (cfg.escape_whitespaces, cfg.split_digits) {
        (true, true) => json!({
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": prepend},
                {"type": "Digits", "individual_digits": true}
            ]
        }),
        (true, false) => json!({
            "type": "Metaspace",
            "replacement": "\u{2581}",
            "prepend_scheme": prepend
        }),
        (false, true) => json!({"type": "Digits", "individual_digits": true}),
        (false, false) => Value::Null,
    };
    let doc = json!({
        "version": "1.0",
        "added_tokens": added_tokens,
        "pre_tokenizer": pretok,
        "model": {
            "type": "Unigram",
            "unk_id": cfg.unk_id,
            "byte_fallback": cfg.byte_fallback,
            "vocab": vocab
        }
    });
    serde_json::to_string_pretty(&doc)
        .map_err(|e| DataLoaderError::InvalidConfig(format!("Failed to serialize JSON: {e}")))
}

/// Applies SentencePiece whitespace collapsing, lowercase, dummy prefix, and `▁` metaspace escaping.
pub(crate) fn normalize_unigram_text<'a>(text: &'a str, cfg: UnigramConfig) -> Cow<'a, str> {
    if !cfg.lowercase
        && !cfg.remove_extra_whitespaces
        && !cfg.add_dummy_prefix
        && (!cfg.escape_whitespaces || !text.contains(' '))
    {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len() + 8);
    let src: Cow<'a, str> = if cfg.lowercase {
        Cow::Owned(text.to_lowercase())
    } else {
        Cow::Borrowed(text)
    };
    let trimmed = if cfg.remove_extra_whitespaces {
        src.trim()
    } else {
        src.as_ref()
    };
    if trimmed.is_empty() {
        return Cow::Owned(out);
    }
    if cfg.add_dummy_prefix && cfg.escape_whitespaces {
        out.push(METASPACE);
    }
    let mut prev_space = false;
    for ch in trimmed.chars() {
        if cfg.remove_extra_whitespaces && ch.is_whitespace() {
            if !prev_space {
                out.push(if cfg.escape_whitespaces {
                    METASPACE
                } else {
                    ' '
                });
                prev_space = true;
            }
        } else {
            prev_space = false;
            if cfg.escape_whitespaces && ch == ' ' {
                out.push(METASPACE);
            } else {
                out.push(ch);
            }
        }
    }
    Cow::Owned(out)
}

pub(crate) fn split_for_digits(text: &str, split_digits: bool) -> Vec<&str> {
    if !split_digits || !text.bytes().any(|b| b.is_ascii_digit()) {
        return vec![text];
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, b) in text.bytes().enumerate() {
        if b.is_ascii_digit() {
            if idx > start {
                out.push(&text[start..idx]);
            }
            out.push(&text[idx..idx + 1]);
            start = idx + 1;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

pub(crate) fn find_next_special(
    text: &str,
    cursor: usize,
    specials: &[(String, u32)],
) -> Option<(usize, usize, u32)> {
    let mut best: Option<(usize, usize, u32)> = None;
    for (st, id) in specials {
        if let Some(rel) = text[cursor..].find(st.as_str()) {
            let pos = cursor + rel;
            if best.is_none_or(|(bp, _, _)| pos < bp) {
                best = Some((pos, st.len(), *id));
            }
        }
    }
    best
}

/// Lossless SentencePiece detokenizer: flushes contiguous `<0xXX>` byte spans as UTF-8
/// without mutating raw byte sequences, restores `▁` -> `' '` on normal pieces, and strips
/// at most one leading dummy space when `add_dummy_prefix` is enabled.
pub(crate) fn decode_unigram_ids(
    ids: &[u32],
    pieces: &[UnigramPiece],
    is_special: &[bool],
    byte_value: &[Option<u8>],
    cfg: UnigramConfig,
    skip_special_tokens: bool,
) -> String {
    let mut out = String::with_capacity(ids.len() * 4);
    let mut pending_bytes: Vec<u8> = Vec::new();
    let mut first_emitted = true;

    let flush_bytes = |pending: &mut Vec<u8>, dst: &mut String| {
        if !pending.is_empty() {
            dst.push_str(&String::from_utf8_lossy(pending));
            pending.clear();
        }
    };

    for &id in ids {
        let idx = id as usize;
        if idx >= pieces.len() {
            continue;
        }
        if skip_special_tokens && is_special[idx] {
            flush_bytes(&mut pending_bytes, &mut out);
            continue;
        }
        if let Some(b) = byte_value[idx] {
            pending_bytes.push(b);
            first_emitted = false;
            continue;
        }
        flush_bytes(&mut pending_bytes, &mut out);
        let piece = &pieces[idx].piece;
        if cfg.escape_whitespaces {
            let mut chars = piece.chars();
            if first_emitted && cfg.add_dummy_prefix && piece.starts_with(METASPACE) {
                chars.next();
            }
            for ch in chars {
                out.push(if ch == METASPACE { ' ' } else { ch });
            }
        } else {
            out.push_str(piece);
        }
        first_emitted = false;
    }
    flush_bytes(&mut pending_bytes, &mut out);
    out
}
