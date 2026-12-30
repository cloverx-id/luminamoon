use hashbrown::HashMap;
use serde_json::Value;

use crate::bpe_pretok::{PreTokenizerMode, detect_hf_pretokenizer, gpt2_token_to_bytes};
use crate::error::{DataLoaderError, Result};

pub struct HfTokenizerParts {
    pub vocab: Vec<(Vec<u8>, u32)>,
    pub merges: Vec<(u32, u32, u32)>,
    pub special_tokens: Vec<(String, u32)>,
    pub pretokenizer: PreTokenizerMode,
    pub add_prefix_space: bool,
    pub unk_id: Option<u32>,
}

pub fn parse_hf_json_parts(json: &str) -> Result<HfTokenizerParts> {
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
        let bytes = if is_byte_level {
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
        if let (Some(&lid), Some(&rid)) = (str_to_id.get(a), str_to_id.get(b))
            && let Some(&mid) = str_to_id.get(&format!("{a}{b}"))
        {
            merges.push((lid, rid, mid));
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
    Ok(HfTokenizerParts {
        vocab,
        merges,
        special_tokens,
        pretokenizer,
        add_prefix_space,
        unk_id,
    })
}
