use hashbrown::HashMap;
use serde_json::Value;
use std::sync::OnceLock;

use crate::error::{DataLoaderError, Result};

/// Pre-tokenization splitting strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizerMode {
    /// GPT-2 / SmolLM2 / standard ByteLevel regex splitting.
    Gpt2,
    /// Llama-3 / Qwen / cl100k style splitting (max 3-digit numbers, case-insensitive contractions).
    Llama3,
    /// Fast ASCII/Unicode whitespace splitting.
    Whitespace,
    /// No pre-splitting (treat entire string as one piece, matching `ByteLevel(use_regex=False)`).
    None,
}

impl PreTokenizerMode {
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "gpt2" | "bytelevel" | "byte_level" => Ok(Self::Gpt2),
            "llama3" | "cl100k" | "qwen" => Ok(Self::Llama3),
            "whitespace" | "space" => Ok(Self::Whitespace),
            "none" | "raw" => Ok(Self::None),
            other => Err(DataLoaderError::InvalidConfig(format!(
                "Unsupported pretokenizer '{other}'. Expected one of: gpt2, llama3, whitespace, none"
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
        for (b, c) in bs.into_iter().zip(cs) {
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
pub fn for_each_piece(text: &str, mode: PreTokenizerMode, mut emit: impl FnMut(&[u8])) {
    if text.is_empty() {
        return;
    }
    match mode {
        PreTokenizerMode::None => emit(text.as_bytes()),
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
                emit(&bytes[start..i]);
            }
        }
        PreTokenizerMode::Gpt2 => split_gpt2(text, &mut emit),
        PreTokenizerMode::Llama3 => split_llama3(text, &mut emit),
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

/// Single-pass O(N) scanner for GPT-2 (`llama3 = false`) and Llama-3 (`llama3 = true`).
fn split_bpe(text: &str, llama3: bool, emit: &mut impl FnMut(&[u8])) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0;

    while i < n {
        // 1. Contractions
        let clen = match_contraction_ascii(bytes, i, llama3);
        if clen > 0 {
            emit(&bytes[i..i + clen]);
            i += clen;
            continue;
        }

        // 2. Peek first char and optional single leading space (` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`)
        let b0 = bytes[i];
        let start = i;
        let has_lead_space = if b0 == b' ' && i + 1 < n {
            let next_b = bytes[i + 1];
            if next_b < 0x80 {
                !is_ascii_ws(next_b) && (!llama3 || !is_ascii_digit(next_b))
            } else {
                let next_ch = text[i + 1..].chars().next().unwrap();
                !next_ch.is_whitespace() && (!llama3 || !next_ch.is_numeric())
            }
        } else {
            false
        };

        if has_lead_space {
            i += 1;
        }

        let cur_b = bytes[i];
        if cur_b < 0x80 {
            if is_ascii_letter(cur_b) {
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
            if is_ascii_digit(cur_b) {
                let max_digits = if llama3 { 3 } else { usize::MAX };
                let mut count = 1usize;
                i += 1;
                while i < n && count < max_digits {
                    let bx = bytes[i];
                    if bx < 0x80 {
                        if is_ascii_digit(bx) {
                            i += 1;
                            count += 1;
                        } else {
                            break;
                        }
                    } else {
                        let ch = text[i..].chars().next().unwrap();
                        if ch.is_numeric() {
                            i += ch.len_utf8();
                            count += 1;
                        } else {
                            break;
                        }
                    }
                }
                emit(&bytes[start..i]);
                continue;
            }
            if !is_ascii_ws(cur_b) {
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
            let mut last_ws_len = 1usize;
            i += 1;
            while i < n {
                let bx = bytes[i];
                if bx < 0x80 {
                    if is_ascii_ws(bx) {
                        last_ws_len = 1;
                        i += 1;
                    } else {
                        break;
                    }
                } else {
                    let ch = text[i..].chars().next().unwrap();
                    if ch.is_whitespace() {
                        last_ws_len = ch.len_utf8();
                        i += last_ws_len;
                    } else {
                        break;
                    }
                }
            }
            if i < n && i - start > last_ws_len {
                // `\s+(?!\S)` leaves the final whitespace char before `\S`.
                i -= last_ws_len;
            }
            emit(&bytes[start..i]);
            continue;
        }

        // Non-ASCII Unicode char (with or without leading space)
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
            let max_digits = if llama3 { 3 } else { usize::MAX };
            let mut count = 1usize;
            while i < n && count < max_digits {
                let ch = text[i..].chars().next().unwrap();
                if ch.is_numeric() {
                    i += ch.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
        } else if ch0.is_whitespace() {
            let mut last_ws_len = ch0.len_utf8();
            while i < n {
                let ch = text[i..].chars().next().unwrap();
                if ch.is_whitespace() {
                    last_ws_len = ch.len_utf8();
                    i += last_ws_len;
                } else {
                    break;
                }
            }
            if i < n && i - start > last_ws_len {
                i -= last_ws_len;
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

fn split_gpt2(text: &str, emit: &mut impl FnMut(&[u8])) {
    split_bpe(text, false, emit);
}

fn split_llama3(text: &str, emit: &mut impl FnMut(&[u8])) {
    split_bpe(text, true, emit);
}

/// Detects pre-tokenizer mode, `add_prefix_space`, and ByteLevel encoding from HF `tokenizer.json`.
pub fn detect_hf_pretokenizer(root: &Value) -> (PreTokenizerMode, bool, bool) {
    let Some(pt) = root.get("pre_tokenizer") else {
        return (PreTokenizerMode::Gpt2, false, true);
    };
    let pt_type = pt.get("type").and_then(Value::as_str).unwrap_or("");
    if pt_type == "ByteLevel" {
        let add_prefix = pt
            .get("add_prefix_space")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let use_regex = pt.get("use_regex").and_then(Value::as_bool).unwrap_or(true);
        let mode = if use_regex {
            PreTokenizerMode::Gpt2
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
        let mut mode = PreTokenizerMode::Gpt2;
        for sub in items {
            let st = sub.get("type").and_then(Value::as_str).unwrap_or("");
            if st == "ByteLevel" {
                is_byte_level = true;
                add_prefix = sub
                    .get("add_prefix_space")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
            } else if st == "Split"
                && let Some(pat) = sub
                    .get("pattern")
                    .and_then(|p| p.get("Regex"))
                    .and_then(Value::as_str)
                && pat.contains("{1,3}")
            {
                mode = PreTokenizerMode::Llama3;
            }
        }
        return (mode, add_prefix, is_byte_level);
    }
    (PreTokenizerMode::Gpt2, false, true)
}
