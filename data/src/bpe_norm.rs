use std::borrow::Cow;

use hashbrown::HashMap;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

use crate::bpe_pretok::{PreTokenizerMode, gpt2_token_to_bytes};
use crate::error::{DataLoaderError, Result};

/// Optional Unicode normalization applied before pre-tokenization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormalizerMode {
    None,
    Nfc,
    Nfkc,
    Nfd,
    Nfkd,
}

impl NormalizerMode {
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "none" | "" => Ok(Self::None),
            "nfc" => Ok(Self::Nfc),
            "nfkc" => Ok(Self::Nfkc),
            "nfd" => Ok(Self::Nfd),
            "nfkd" => Ok(Self::Nfkd),
            other => Err(DataLoaderError::InvalidConfig(format!(
                "Unsupported normalizer '{other}'. Expected one of: none, nfc, nfkc, nfd, nfkd"
            ))),
        }
    }
}

/// Normalizes `text` with a zero-allocation ASCII fast path when no normalization or lowercasing is needed.
#[inline]
pub fn normalize_text<'a>(text: &'a str, mode: NormalizerMode, lowercase: bool) -> Cow<'a, str> {
    if mode == NormalizerMode::None && !lowercase {
        return Cow::Borrowed(text);
    }
    if text.is_ascii() {
        if !lowercase {
            return Cow::Borrowed(text);
        }
        if !text.bytes().any(|b| b.is_ascii_uppercase()) {
            return Cow::Borrowed(text);
        }
        return Cow::Owned(text.to_ascii_lowercase());
    }
    let normalized: String = match mode {
        NormalizerMode::None => text.to_owned(),
        NormalizerMode::Nfc => text.nfc().collect(),
        NormalizerMode::Nfkc => text.nfkc().collect(),
        NormalizerMode::Nfd => text.nfd().collect(),
        NormalizerMode::Nfkd => text.nfkd().collect(),
    };
    if lowercase {
        Cow::Owned(normalized.to_lowercase())
    } else {
        Cow::Owned(normalized)
    }
}

/// Parses hex byte fallback tokens of the form `<0x00>` through `<0xFF>`.
#[inline]
pub fn parse_hex_byte_token(tok: &str) -> Option<u8> {
    let b = tok.as_bytes();
    if b.len() == 6
        && b[0] == b'<'
        && b[1] == b'0'
        && (b[2] == b'x' || b[2] == b'X')
        && b[5] == b'>'
    {
        let hi = hex_nibble(b[3])?;
        let lo = hex_nibble(b[4])?;
        return Some((hi << 4) | lo);
    }
    None
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Auto-detects Unicode normalization and lowercasing settings from Hugging Face `tokenizer.json`.
pub fn detect_hf_normalizer(root: &Value) -> (NormalizerMode, bool) {
    let Some(norm) = root.get("normalizer") else {
        return (NormalizerMode::None, false);
    };
    let mut mode = NormalizerMode::None;
    let mut lowercase = false;
    inspect_norm_node(norm, &mut mode, &mut lowercase);
    (mode, lowercase)
}

fn inspect_norm_node(node: &Value, mode: &mut NormalizerMode, lowercase: &mut bool) {
    let ty = node.get("type").and_then(Value::as_str).unwrap_or("");
    match ty {
        "NFC" => *mode = NormalizerMode::Nfc,
        "NFKC" => *mode = NormalizerMode::Nfkc,
        "NFD" => *mode = NormalizerMode::Nfd,
        "NFKD" => *mode = NormalizerMode::Nfkd,
        "Lowercase" => *lowercase = true,
        "Sequence" => {
            if let Some(items) = node.get("normalizers").and_then(Value::as_array) {
                for sub in items {
                    inspect_norm_node(sub, mode, lowercase);
                }
            }
        }
        _ => {}
    }
}

/// Parsed fields extracted from a Hugging Face `tokenizer.json` payload.
pub struct ParsedHfTokenizer {
    pub vocab: Vec<(Vec<u8>, u32)>,
    pub merges: Vec<(u32, u32, u32)>,
    pub special_tokens: Vec<(String, u32)>,
    pub pretokenizer: PreTokenizerMode,
    pub normalizer: NormalizerMode,
    pub lowercase: bool,
    pub add_prefix_space: bool,
    pub byte_fallback: bool,
    pub split_digits: bool,
    pub split_punctuation: bool,
    pub unk_id: Option<u32>,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
}

impl ParsedHfTokenizer {
    pub fn to_config(&self) -> crate::bpe_cache::TokenizerConfig {
        crate::bpe_cache::TokenizerConfig {
            pretokenizer: self.pretokenizer,
            normalizer: self.normalizer,
            lowercase: self.lowercase,
            add_prefix_space: self.add_prefix_space,
            byte_fallback: self.byte_fallback,
            split_digits: self.split_digits,
            split_punctuation: self.split_punctuation,
            unk_id: self.unk_id,
            bos_id: self.bos_id,
            eos_id: self.eos_id,
        }
    }
}

/// Parses a Hugging Face `tokenizer.json` string into vocabulary, merges, specials, and config.
pub fn parse_hf_tokenizer_json(
    json: &str,
    normalizer_override: Option<NormalizerMode>,
    lowercase_override: Option<bool>,
    byte_fallback: bool,
    split_digits_override: Option<bool>,
    split_punctuation_override: Option<bool>,
) -> Result<ParsedHfTokenizer> {
    let root: Value = serde_json::from_str(json)
        .map_err(|e| DataLoaderError::InvalidConfig(format!("Invalid tokenizer JSON: {e}")))?;
    let model = root.get("model").ok_or_else(|| {
        DataLoaderError::InvalidConfig("Missing 'model' in tokenizer.json".to_owned())
    })?;
    let vocab_obj = model
        .get("vocab")
        .and_then(Value::as_object)
        .ok_or_else(|| DataLoaderError::InvalidConfig("Missing 'model.vocab' object".to_owned()))?;
    let (pretokenizer, add_prefix_space, is_byte_level) = detect_hf_pretokenizer(&root);
    let (det_norm, det_lower) = detect_hf_normalizer(&root);

    let mut vocab = Vec::with_capacity(vocab_obj.len());
    let mut str_to_id: HashMap<String, u32> = HashMap::with_capacity(vocab_obj.len());
    for (tok_str, id_val) in vocab_obj {
        let id_u64 = id_val.as_u64().ok_or_else(|| {
            DataLoaderError::InvalidConfig(format!("Non-integer vocab id for '{tok_str}'"))
        })?;
        let id = u32::try_from(id_u64).map_err(|_| {
            DataLoaderError::InvalidConfig(format!(
                "Vocab id {id_u64} out of u32 range for '{tok_str}'"
            ))
        })?;
        str_to_id.insert(tok_str.clone(), id);
        let bytes = if is_byte_level && parse_hex_byte_token(tok_str).is_none() {
            gpt2_token_to_bytes(tok_str).unwrap_or_else(|| tok_str.as_bytes().to_vec())
        } else {
            tok_str.as_bytes().to_vec()
        };
        vocab.push((bytes, id));
    }

    let merges_arr = model
        .get("merges")
        .and_then(Value::as_array)
        .ok_or_else(|| DataLoaderError::InvalidConfig("Missing 'model.merges' array".to_owned()))?;
    let mut merges = Vec::with_capacity(merges_arr.len());
    for entry in merges_arr {
        let (a, b) = if let Some(s) = entry.as_str() {
            let mut parts = s.splitn(2, ' ');
            (parts.next().unwrap_or(""), parts.next().unwrap_or(""))
        } else if let Some(pair) = entry.as_array()
            && pair.len() == 2
            && let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
        {
            (a, b)
        } else {
            continue;
        };
        if let (Some(&lid), Some(&rid)) = (str_to_id.get(a), str_to_id.get(b)) {
            let combined = format!("{a}{b}");
            if let Some(&mid) = str_to_id.get(&combined) {
                merges.push((lid, rid, mid));
            }
        }
    }

    let mut special_tokens = Vec::new();
    if let Some(added) = root.get("added_tokens").and_then(Value::as_array) {
        for item in added {
            if let (Some(c), Some(id_u64)) = (
                item.get("content").and_then(Value::as_str),
                item.get("id").and_then(Value::as_u64),
            ) {
                if c.is_empty() {
                    continue;
                }
                let id = u32::try_from(id_u64).map_err(|_| {
                    DataLoaderError::InvalidConfig(format!(
                        "Added token id {id_u64} out of u32 range for '{c}'"
                    ))
                })?;
                special_tokens.push((c.to_owned(), id));
            }
        }
    }

    let unk_id = model
        .get("unk_token")
        .and_then(Value::as_str)
        .and_then(|u| str_to_id.get(u).copied());
    let mut bos_id = None;
    let mut eos_id = None;
    if let Some(pp) = root.get("post_processor")
        && pp.get("type").and_then(Value::as_str) == Some("TemplateProcessing")
        && let Some(single) = pp.get("single").and_then(Value::as_array)
        && let Some(st_map) = pp.get("special_tokens").and_then(Value::as_object)
    {
        let seq_pos = single.iter().position(|e| e.get("Sequence").is_some());
        for (idx, item) in single.iter().enumerate() {
            if let Some(key) = item
                .get("SpecialToken")
                .and_then(|s| s.get("id"))
                .and_then(Value::as_str)
                && let Some(id_u64) = st_map
                    .get(key)
                    .and_then(|v| v.get("ids"))
                    .and_then(Value::as_array)
                    .and_then(|a| a.first())
                    .and_then(Value::as_u64)
                && let Ok(id) = u32::try_from(id_u64)
            {
                if seq_pos.is_some_and(|sp| idx < sp) && bos_id.is_none() {
                    bos_id = Some(id);
                } else if seq_pos.is_some_and(|sp| idx > sp) && eos_id.is_none() {
                    eos_id = Some(id);
                }
            }
        }
    }
    let json_fb = model
        .get("byte_fallback")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let (det_digits, det_punct) = detect_hf_split_flags(&root);

    Ok(ParsedHfTokenizer {
        vocab,
        merges,
        special_tokens,
        pretokenizer,
        normalizer: normalizer_override.unwrap_or(det_norm),
        lowercase: lowercase_override.unwrap_or(det_lower),
        add_prefix_space,
        byte_fallback: byte_fallback || json_fb,
        split_digits: split_digits_override.unwrap_or(det_digits),
        split_punctuation: split_punctuation_override.unwrap_or(det_punct),
        unk_id,
        bos_id,
        eos_id,
    })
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
                if sub.get("use_regex").and_then(Value::as_bool) == Some(false)
                    && mode != PreTokenizerMode::Digit3
                {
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

fn detect_hf_split_flags(root: &Value) -> (bool, bool) {
    let mut digits = false;
    let mut punct = false;
    if let Some(pt) = root.get("pre_tokenizer") {
        let mut stack = vec![pt];
        while let Some(node) = stack.pop() {
            let ty = node.get("type").and_then(Value::as_str).unwrap_or("");
            if ty == "Digits"
                && node
                    .get("individual_digits")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
            {
                digits = true;
            } else if ty == "Punctuation" {
                punct = true;
            } else if ty == "Sequence"
                && let Some(items) = node.get("pretokenizers").and_then(Value::as_array)
            {
                for sub in items {
                    stack.push(sub);
                }
            }
        }
    }
    (digits, punct)
}

/// Validates special tokens (non-empty) and dense vocab span allocation bounds.
pub fn validate_vocab_span_slots(
    vocab: &[(Vec<u8>, u32)],
    special_tokens: &[(String, u32)],
) -> Result<usize> {
    for (st, _) in special_tokens {
        if st.is_empty() {
            return Err(DataLoaderError::InvalidConfig(
                "Special token string must not be empty".to_owned(),
            ));
        }
    }
    let total_entries = vocab.len().saturating_add(special_tokens.len());
    if total_entries == 0 {
        return Ok(0);
    }
    let max_id = vocab
        .iter()
        .map(|(_, id)| *id)
        .chain(special_tokens.iter().map(|(_, id)| *id))
        .max()
        .unwrap_or(0) as usize;
    let max_allowed = total_entries.saturating_mul(4).clamp(65_536, 2_000_000);
    if max_id >= max_allowed {
        return Err(DataLoaderError::InvalidConfig(format!(
            "Vocab token id {max_id} exceeds dense span limit ({max_allowed}) for {total_entries} entries"
        )));
    }
    Ok(max_id + 1)
}
