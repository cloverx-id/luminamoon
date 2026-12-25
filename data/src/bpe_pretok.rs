use hashbrown::HashMap;
use serde_json::Value;
use std::sync::OnceLock;

use crate::error::{DataLoaderError, Result};

/// Pre-tokenization splitting strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizerMode {
    /// Standard Byte-Level BPE splitting (leading-space words, contractions, digits, punctuation).
    ByteLevel,
    /// Byte-Level BPE splitting with 1..3-digit numeric chunking and case-insensitive contractions.
    Digit3,
    /// Fast ASCII/Unicode whitespace splitting.
    Whitespace,
    /// No pre-splitting (treat entire string as one piece, matching `ByteLevel(use_regex=False)`).
    None,
}

impl PreTokenizerMode {
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "byte_level" | "bytelevel" | "gpt2" => Ok(Self::ByteLevel),
            "digit3" | "modern" | "llama3" | "cl100k" | "qwen" => Ok(Self::Digit3),
            "whitespace" | "space" => Ok(Self::Whitespace),
            "none" | "raw" => Ok(Self::None),
            other => Err(DataLoaderError::InvalidConfig(format!(
                "Unsupported pretokenizer '{other}'. Expected one of: byte_level, digit3, whitespace, none"
            ))),
        }
    }
}

/// Builds the standard GPT-2 byte <-> Unicode scalar bijection (`bytes_to_unicode`).
pub fn gpt2_byte_to_char_table() -> &'static [char; 256] {
    static TABLE: OnceLock<[char; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut bs = Vec::with_capacity(256);
        for b in b'!'..=b'~' {
            bs.push(b);
        }
        for b in 0xA1u8..=0xACu8 {
            bs.push(b);
        }
        for b in 0xAEu8..=0xFFu8 {
            bs.push(b);
        }
        let mut present = [false; 256];
        for &b in &bs {
            present[b as usize] = true;
        }
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0..=255u8 {
            if !present[b as usize] {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut out = ['\0'; 256];
        for (b, c) in bs.into_iter().zip(cs.into_iter()) {
            out[b as usize] = char::from_u32(c).unwrap_or('\0');
        }
        out
    })
}

/// Decodes a GPT-2 ByteLevel-encoded token string (e.g. `"Ġhello"`) back into raw UTF-8 bytes.
pub fn gpt2_token_to_bytes(token: &str) -> Option<Vec<u8>> {
    static INV: OnceLock<HashMap<char, u8>> = OnceLock::new();
    let inv = INV.get_or_init(|| {
        let fwd = gpt2_byte_to_char_table();
        let mut m = HashMap::with_capacity(256);
        for (b, &ch) in fwd.iter().enumerate() {
            m.insert(ch, b as u8);
        }
        m
    });
    let mut out = Vec::with_capacity(token.len());
    for ch in token.chars() {
        out.push(*inv.get(&ch)?);
    }
    Some(out)
}

/// Encodes raw bytes into a GPT-2 ByteLevel-encoded token string.
pub fn bytes_to_gpt2_token(bytes: &[u8]) -> String {
    let fwd = gpt2_byte_to_char_table();
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(fwd[b as usize]);
    }
    out
}

#[inline(always)]
fn is_ascii_letter(b: u8) -> bool {
    b.is_ascii_alphabetic()
}

#[inline(always)]
fn is_ascii_digit(b: u8) -> bool {
    b.is_ascii_digit()
}

#[inline(always)]
fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

/// Fast zero-allocation pre-tokenizer calling `emit(&piece_bytes)` for every piece.
/// When `split_digits` is `true`, each ASCII digit is emitted as an isolated single-digit piece.
/// When `split_punctuation` is `true`, each ASCII punctuation character is emitted as an isolated piece.
pub fn for_each_piece(
    text: &str,
    mode: PreTokenizerMode,
    split_digits: bool,
    split_punctuation: bool,
    mut emit: impl FnMut(&[u8]),
) {
    if text.is_empty() {
        return;
    }
    let mut wrapped = |piece: &[u8]| {
        if !split_digits && !split_punctuation {
            emit(piece);
            return;
        }
        split_isolated_chars(piece, split_digits, split_punctuation, &mut emit);
    };
    match mode {
        PreTokenizerMode::None => wrapped(text.as_bytes()),
        PreTokenizerMode::Whitespace => {
            let bytes = text.as_bytes();
            let mut i = 0;
            let n = bytes.len();
            while i < n {
                let start = i;
                let ws = is_ascii_ws(bytes[i]);
                i += 1;
                while i < n && is_ascii_ws(bytes[i]) == ws {
                    i += 1;
                }
                wrapped(&bytes[start..i]);
            }
        }
        PreTokenizerMode::ByteLevel => split_byte_level(text, &mut wrapped),
        PreTokenizerMode::Digit3 => split_digit3(text, &mut wrapped),
    }
}

/// Splits isolated ASCII digits and/or ASCII punctuation characters into standalone pieces.
#[inline]
fn split_isolated_chars(
    piece: &[u8],
    split_digits: bool,
    split_punctuation: bool,
    emit: &mut impl FnMut(&[u8]),
) {
    let n = piece.len();
    let mut start = 0;
    let mut i = 0;
    while i < n {
        let b = piece[i];
        let isolate =
            (split_digits && b.is_ascii_digit()) || (split_punctuation && b.is_ascii_punctuation());
        if isolate {
            if i > start {
                emit(&piece[start..i]);
            }
            emit(&piece[i..i + 1]);
            i += 1;
            start = i;
        } else {
            i += 1;
        }
    }
    if start < n {
        emit(&piece[start..n]);
    }
}

fn match_contraction_ascii(bytes: &[u8], i: usize, case_insensitive: bool) -> usize {
    if i >= bytes.len() || bytes[i] != b'\'' {
        return 0;
    }
    let rem = bytes.len() - i;
    if rem >= 3 {
        let a = if case_insensitive {
            bytes[i + 1].to_ascii_lowercase()
        } else {
            bytes[i + 1]
        };
        let b = if case_insensitive {
            bytes[i + 2].to_ascii_lowercase()
        } else {
            bytes[i + 2]
        };
        if matches!((a, b), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return 3;
        }
    }
    if rem >= 2 {
        let a = if case_insensitive {
            bytes[i + 1].to_ascii_lowercase()
        } else {
            bytes[i + 1]
        };
        if matches!(a, b's' | b't' | b'm' | b'd') {
            return 2;
        }
    }
    0
}

/// Hand-written standard Byte-Level BPE scanner.
fn split_byte_level(text: &str, emit: &mut impl FnMut(&[u8])) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0;

    while i < n {
        // 1. Contractions
        let clen = match_contraction_ascii(bytes, i, false);
        if clen > 0 {
            emit(&bytes[i..i + clen]);
            i += clen;
            continue;
        }

        // 2. Fast ASCII path
        let b0 = bytes[i];
        if b0 < 0x80 {
            let has_lead_space =
                b0 == b' ' && i + 1 < n && bytes[i + 1] < 0x80 && !is_ascii_ws(bytes[i + 1]);
            if has_lead_space || !is_ascii_ws(b0) {
                let start = i;
                if has_lead_space {
                    i += 1;
                }
                let c = bytes[i];
                if is_ascii_letter(c) {
                    i += 1;
                    while i < n {
                        let bx = bytes[i];
                        if bx < 0x80 {
                            if is_ascii_letter(bx) {
                                i += 1;
                            } else {
                                break;
                            }
                        } else {
                            let ch = text[i..].chars().next().unwrap();
                            if ch.is_alphabetic() {
                                i += ch.len_utf8();
                            } else {
                                break;
                            }
                        }
                    }
                    emit(&bytes[start..i]);
                    continue;
                }
                if is_ascii_digit(c) {
                    i += 1;
                    while i < n && bytes[i] < 0x80 && is_ascii_digit(bytes[i]) {
                        i += 1;
                    }
                    emit(&bytes[start..i]);
                    continue;
                }
                // Punctuation / symbols: ` ?[^\s\p{L}\p{N}]+`
                i += 1;
                while i < n {
                    let bx = bytes[i];
                    if bx < 0x80 {
                        if !is_ascii_ws(bx) && !is_ascii_letter(bx) && !is_ascii_digit(bx) {
                            i += 1;
                        } else {
                            break;
                        }
                    } else {
                        let ch = text[i..].chars().next().unwrap();
                        if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
                            i += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                }
                emit(&bytes[start..i]);
                continue;
            }

            // Whitespace run: `\s+(?!\S)|\s+`
            let start = i;
            i += 1;
            while i < n && bytes[i] < 0x80 && is_ascii_ws(bytes[i]) {
                i += 1;
            }
            if i - start > 1 && i < n && bytes[i - 1] == b' ' {
                // Leave trailing single space for the next word (` ?\p{L}+`).
                i -= 1;
            }
            emit(&bytes[start..i]);
            continue;
        }

        // 3. Non-ASCII Unicode fallback
        let start = i;
        let ch0 = text[i..].chars().next().unwrap();
        i += ch0.len_utf8();
        if ch0.is_alphabetic() {
            while i < n {
                let ch = text[i..].chars().next().unwrap();
                if ch.is_alphabetic() {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
        } else if ch0.is_numeric() {
            while i < n {
                let ch = text[i..].chars().next().unwrap();
                if ch.is_numeric() {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
        } else if ch0.is_whitespace() {
            while i < n {
                let ch = text[i..].chars().next().unwrap();
                if ch.is_whitespace() {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
        } else {
            while i < n {
                let ch = text[i..].chars().next().unwrap();
                if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
        }
        emit(&bytes[start..i]);
    }
}

/// Hand-written Byte-Level BPE scanner with 3-digit numeric chunking and case-insensitive contractions.
fn split_digit3(text: &str, emit: &mut impl FnMut(&[u8])) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0;

    while i < n {
        let clen = match_contraction_ascii(bytes, i, true);
        if clen > 0 {
            emit(&bytes[i..i + clen]);
            i += clen;
            continue;
        }
        let b0 = bytes[i];
        if b0 < 0x80 && is_ascii_digit(b0) {
            let start = i;
            let end = (i + 3).min(n);
            i += 1;
            while i < end && bytes[i] < 0x80 && is_ascii_digit(bytes[i]) {
                i += 1;
            }
            emit(&bytes[start..i]);
            continue;
        }
        let mut emitted_one = false;
        split_byte_level(&text[i..], &mut |piece| {
            if !emitted_one {
                emit(piece);
                i += piece.len();
                emitted_one = true;
            }
        });
        if !emitted_one {
            break;
        }
    }
}

/// Detects pre-tokenizer mode, `add_prefix_space`, and ByteLevel encoding from HF `tokenizer.json`.
pub fn detect_hf_pretokenizer(root: &Value) -> (PreTokenizerMode, bool, bool) {
    let Some(pt) = root.get("pre_tokenizer") else {
        return (PreTokenizerMode::ByteLevel, false, true);
    };
    let pt_type = pt.get("type").and_then(Value::as_str).unwrap_or("");
    if pt_type == "ByteLevel" {
        let add_prefix = pt
            .get("add_prefix_space")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let use_regex = pt.get("use_regex").and_then(Value::as_bool).unwrap_or(true);
        let mode = if use_regex {
            PreTokenizerMode::ByteLevel
        } else {
            PreTokenizerMode::None
        };
        return (mode, add_prefix, true);
    }
    if pt_type == "Sequence"
        && let Some(items) = pt.get("pretokenizers").and_then(Value::as_array)
    {
        let mut is_byte_level = false;
        let mut add_prefix = false;
        let mut mode = PreTokenizerMode::ByteLevel;
        for sub in items {
            let st = sub.get("type").and_then(Value::as_str).unwrap_or("");
            if st == "ByteLevel" {
                is_byte_level = true;
                add_prefix = sub
                    .get("add_prefix_space")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if sub.get("use_regex").and_then(Value::as_bool) == Some(false) {
                    mode = PreTokenizerMode::None;
                }
            } else if st == "Split"
                && let Some(pat) = sub
                    .get("pattern")
                    .and_then(|p| p.get("Regex"))
                    .and_then(Value::as_str)
                && pat.contains("{1,3}")
            {
                mode = PreTokenizerMode::Digit3;
            }
        }
        return (mode, add_prefix, is_byte_level);
    }
    (PreTokenizerMode::ByteLevel, false, true)
}
