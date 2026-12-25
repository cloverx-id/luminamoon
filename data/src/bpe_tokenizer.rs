use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use hashbrown::HashMap;
use rayon::prelude::*;
use serde_json::Value;

use crate::bpe_cache::{
    FastMap, INLINE_KEY_CAP, INLINE_VAL_CAP, InlinePieceKey, TLS_BPE, TlsBpeScratch, cache_insert,
    merge_chunks,
};
use crate::bpe_pretok::{
    PreTokenizerMode, bytes_to_gpt2_token, detect_hf_pretokenizer, for_each_piece,
    gpt2_token_to_bytes,
};
use crate::error::{DataLoaderError, Result};
use crate::string_tensor::StringTensor;

static NEXT_TOKENIZER_ID: AtomicU64 = AtomicU64::new(1);

#[inline(always)]
fn pair_key(left: u32, right: u32) -> u64 {
    ((left as u64) << 32) | (right as u64)
}

/// High-throughput Rust Byte-Level BPE tokenizer compatible with
/// Hugging Face `tokenizer.json` and explicit byte-level vocabularies.
#[derive(Clone)]
pub struct FastBPETokenizer {
    id: u64,
    byte_to_id: [u32; 256],
    has_byte: [bool; 256],
    pair_ranks: FastMap<u64, (u32, u32)>,
    /// Flat contiguous vocab byte pool + `(offset, len)` spans for cache-local decoding (zero pointer chasing).
    vocab_pool: Vec<u8>,
    vocab_spans: Vec<(u32, u16)>,
    token_to_id: HashMap<String, u32>,
    special_tokens: Vec<(String, u32)>,
    pretokenizer: PreTokenizerMode,
    add_prefix_space: bool,
    unk_id: Option<u32>,
}

impl FastBPETokenizer {
    pub fn from_parts(
        vocab: Vec<(Vec<u8>, u32)>,
        merges: Vec<(u32, u32, u32)>,
        special_tokens: Vec<(String, u32)>,
        pretokenizer: PreTokenizerMode,
        add_prefix_space: bool,
        unk_id: Option<u32>,
    ) -> Result<Self> {
        let max_id = vocab
            .iter()
            .map(|(_, id)| *id)
            .chain(special_tokens.iter().map(|(_, id)| *id))
            .max()
            .unwrap_or(0) as usize;

        let mut tmp_bytes = vec![Vec::new(); max_id + 1];
        let mut byte_to_id = [0u32; 256];
        let mut has_byte = [false; 256];
        let mut token_to_id = HashMap::with_capacity(vocab.len() + special_tokens.len());

        for (raw, id) in vocab {
            let idx = id as usize;
            if raw.len() == 1 {
                byte_to_id[raw[0] as usize] = id;
                has_byte[raw[0] as usize] = true;
            }
            token_to_id.insert(bytes_to_gpt2_token(&raw), id);
            if let Ok(s) = std::str::from_utf8(&raw) {
                token_to_id.entry(s.to_owned()).or_insert(id);
            }
            tmp_bytes[idx] = raw;
        }
        for (st, id) in &special_tokens {
            token_to_id.insert(st.clone(), *id);
            let idx = *id as usize;
            if idx < tmp_bytes.len() && tmp_bytes[idx].is_empty() {
                tmp_bytes[idx] = st.as_bytes().to_vec();
            }
        }

        // Pack all token byte strings into one contiguous cache-friendly pool.
        let total_pool: usize = tmp_bytes.iter().map(Vec::len).sum();
        let mut vocab_pool = Vec::with_capacity(total_pool);
        let mut vocab_spans = Vec::with_capacity(tmp_bytes.len());
        for tok in tmp_bytes {
            let off = vocab_pool.len() as u32;
            let len = tok.len().min(u16::MAX as usize) as u16;
            vocab_pool.extend_from_slice(&tok[..len as usize]);
            vocab_spans.push((off, len));
        }

        let mut pair_ranks = FastMap::with_capacity_and_hasher(merges.len(), Default::default());
        for (rank, (l, r, merged)) in merges.into_iter().enumerate() {
            pair_ranks.insert(pair_key(l, r), (rank as u32, merged));
        }

        let mut sorted_specials = special_tokens;
        sorted_specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        Ok(Self {
            id: NEXT_TOKENIZER_ID.fetch_add(1, Ordering::Relaxed),
            byte_to_id,
            has_byte,
            pair_ranks,
            vocab_pool,
            vocab_spans,
            token_to_id,
            special_tokens: sorted_specials,
            pretokenizer,
            add_prefix_space,
            unk_id,
        })
    }

    pub fn from_hf_json_file(path: &str) -> Result<Self> {
        let content = fs::read_to_string(path).map_err(|e| {
            DataLoaderError::InvalidConfig(format!("Failed to read tokenizer JSON '{path}': {e}"))
        })?;
        Self::from_hf_json_str(&content)
    }

    pub fn from_hf_json_str(json: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(json)
            .map_err(|e| DataLoaderError::InvalidConfig(format!("Invalid tokenizer JSON: {e}")))?;
        let model = root.get("model").ok_or_else(|| {
            DataLoaderError::InvalidConfig("Missing 'model' in tokenizer.json".to_owned())
        })?;
        let vocab_obj = model.get("vocab").and_then(Value::as_object).ok_or_else(|| {
            DataLoaderError::InvalidConfig("Missing 'model.vocab' object".to_owned())
        })?;
        let (pretokenizer, add_prefix_space, is_byte_level) = detect_hf_pretokenizer(&root);
        let mut raw_vocab = Vec::with_capacity(vocab_obj.len());
        let mut str_to_id: HashMap<String, u32> = HashMap::with_capacity(vocab_obj.len());
        for (tok_str, id_val) in vocab_obj {
            let id = id_val.as_u64().ok_or_else(|| {
                DataLoaderError::InvalidConfig(format!("Non-integer vocab id for '{tok_str}'"))
            })? as u32;
            str_to_id.insert(tok_str.clone(), id);
            let bytes = if is_byte_level {
                gpt2_token_to_bytes(tok_str).unwrap_or_else(|| tok_str.as_bytes().to_vec())
            } else {
                tok_str.as_bytes().to_vec()
            };
            raw_vocab.push((bytes, id));
        }
        let merges_arr = model.get("merges").and_then(Value::as_array).ok_or_else(|| {
            DataLoaderError::InvalidConfig("Missing 'model.merges' array".to_owned())
        })?;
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
                if let (Some(c), Some(id)) = (item.get("content").and_then(Value::as_str), item.get("id").and_then(Value::as_u64)) {
                    special_tokens.push((c.to_owned(), id as u32));
                }
            }
        }
        let unk_id = model.get("unk_token").and_then(Value::as_str).and_then(|u| str_to_id.get(u).copied());
        Self::from_parts(raw_vocab, merges, special_tokens, pretokenizer, add_prefix_space, unk_id)
    }

    #[inline]
    pub fn vocab_size(&self) -> usize { self.vocab_spans.len() }

    #[inline]
    pub fn token_to_id(&self, token: &str) -> Option<u32> { self.token_to_id.get(token).copied() }

    #[inline]
    fn token_bytes(&self, id: u32) -> &[u8] {
        self.vocab_spans.get(id as usize).map_or(&[], |&(o, l)| &self.vocab_pool[o as usize..o as usize + l as usize])
    }

    #[inline]
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        let b = self.token_bytes(id);
        if b.is_empty() { None } else { Some(String::from_utf8_lossy(b).into_owned()) }
    }

    pub fn encode_into(&self, text: &str, out_ids: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        TLS_BPE.with(|cell| {
            let mut scratch = cell.borrow_mut();
            if scratch.tok_id != self.id {
                scratch.cache.clear();
                scratch.tok_id = self.id;
            }
            if self.special_tokens.is_empty() {
                self.encode_segment(text, &mut scratch, out_ids);
            } else {
                self.encode_with_specials(text, &mut scratch, out_ids);
            }
        });
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity((text.len() / 4).max(8));
        self.encode_into(text, &mut out);
        out
    }

    pub fn encode_batch(&self, texts: &[&str]) -> Vec<Vec<u32>> {
        texts.par_iter().map(|t| self.encode(t)).collect()
    }

    pub fn encode_batch_flat(&self, texts: &[&str]) -> (Vec<u32>, Vec<u64>) {
        if texts.is_empty() {
            return (Vec::new(), vec![0]);
        }
        let chunk_size = (texts.len() / (rayon::current_num_threads() * 4).max(1)).max(16);
        let chunks: Vec<(Vec<u32>, Vec<u32>)> = texts
            .par_chunks(chunk_size)
            .map(|slice| {
                let mut ids = Vec::with_capacity(slice.len() * 64);
                let mut lens = Vec::with_capacity(slice.len());
                for &s in slice {
                    let before = ids.len();
                    self.encode_into(s, &mut ids);
                    lens.push((ids.len() - before) as u32);
                }
                (ids, lens)
            })
            .collect();
        merge_chunks(chunks, texts.len())
    }

    /// Zero-copy chunked Rayon encoding directly over a [`StringTensor`].
    pub fn encode_string_tensor_flat(&self, st: &StringTensor) -> (Vec<u32>, Vec<u64>) {
        let n = st.len();
        if n == 0 {
            return (Vec::new(), vec![0]);
        }
        let chunk_size = (n / (rayon::current_num_threads() * 4).max(1)).max(16);
        let num_chunks = n.div_ceil(chunk_size);
        let chunks: Vec<(Vec<u32>, Vec<u32>)> = (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let start = c * chunk_size;
                let end = (start + chunk_size).min(n);
                let mut ids = Vec::with_capacity((end - start) * 64);
                let mut lens = Vec::with_capacity(end - start);
                for i in start..end {
                    let before = ids.len();
                    self.encode_into(st.get(i).unwrap_or(""), &mut ids);
                    lens.push((ids.len() - before) as u32);
                }
                (ids, lens)
            })
            .collect();
        merge_chunks(chunks, n)
    }

    pub fn encode_string_tensor(&self, st: &StringTensor) -> Vec<Vec<u32>> {
        (0..st.len())
            .into_par_iter()
            .map(|i| self.encode(st.get(i).unwrap_or("")))
            .collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id));
        }
        match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        }
    }

    pub fn decode_batch(&self, batches: &[Vec<u32>]) -> Vec<String> {
        batches.par_iter().map(|ids| self.decode(ids)).collect()
    }

    /// Parallel decode from a flat contiguous `u32` token slice + document `offsets` directly into a [`StringTensor`].
    pub fn decode_flat_to_string_tensor(&self, flat_ids: &[u32], offsets: &[u64]) -> Result<StringTensor> {
        if offsets.is_empty() {
            return StringTensor::try_from_strings(Vec::<String>::new());
        }
        let n_docs = offsets.len() - 1;
        let docs: Vec<String> = (0..n_docs)
            .into_par_iter()
            .map(|i| {
                let start = (offsets[i] as usize).min(flat_ids.len());
                let end = (offsets[i + 1] as usize).min(flat_ids.len());
                if start >= end {
                    String::new()
                } else {
                    self.decode(&flat_ids[start..end])
                }
            })
            .collect();
        StringTensor::try_from_strings(docs)
    }

    fn encode_with_specials(&self, text: &str, scratch: &mut TlsBpeScratch, out: &mut Vec<u32>) {
        let mut cursor = 0;
        let bytes = text.as_bytes();
        while cursor < bytes.len() {
            let mut next_match: Option<(usize, usize, u32)> = None;
            for (st, id) in &self.special_tokens {
                if let Some(rel) = text[cursor..].find(st.as_str()) {
                    let pos = cursor + rel;
                    if next_match.is_none_or(|(best_pos, _, _)| pos < best_pos) {
                        next_match = Some((pos, st.len(), *id));
                    }
                }
            }
            if let Some((pos, len, sid)) = next_match {
                if pos > cursor {
                    self.encode_segment(&text[cursor..pos], scratch, out);
                }
                out.push(sid);
                cursor = pos + len;
            } else {
                self.encode_segment(&text[cursor..], scratch, out);
                break;
            }
        }
    }

    fn encode_segment(&self, text: &str, scratch: &mut TlsBpeScratch, out: &mut Vec<u32>) {
        if self.add_prefix_space && !text.starts_with(' ') {
            let mut prefixed = String::with_capacity(text.len() + 1);
            prefixed.push(' ');
            prefixed.push_str(text);
            for_each_piece(&prefixed, self.pretokenizer, |piece| {
                self.encode_piece(piece, scratch, out);
            });
        } else {
            for_each_piece(text, self.pretokenizer, |piece| {
                self.encode_piece(piece, scratch, out);
            });
        }
    }

    #[inline]
    fn encode_piece(&self, piece: &[u8], scratch: &mut TlsBpeScratch, out: &mut Vec<u32>) {
        let plen = piece.len();
        if plen == 0 {
            return;
        }
        if plen == 1 {
            let b = piece[0] as usize;
            if self.has_byte[b] {
                out.push(self.byte_to_id[b]);
            } else if let Some(u) = self.unk_id {
                out.push(u);
            }
            return;
        }
        if plen <= INLINE_KEY_CAP {
            let key = InlinePieceKey::from_slice(piece);
            if let Some(val) = scratch.cache.get(&key) {
                out.extend_from_slice(&val.ids[..val.len as usize]);
                return;
            }
            if plen == 2 && self.has_byte[piece[0] as usize] && self.has_byte[piece[1] as usize] {
                let l = self.byte_to_id[piece[0] as usize];
                let r = self.byte_to_id[piece[1] as usize];
                if let Some(&(_, merged)) = self.pair_ranks.get(&pair_key(l, r)) {
                    out.push(merged);
                    cache_insert(&mut scratch.cache, key, &[merged]);
                } else {
                    out.push(l);
                    out.push(r);
                    cache_insert(&mut scratch.cache, key, &[l, r]);
                }
                return;
            }
            self.bpe_merge_into_work(piece, &mut scratch.work);
            out.extend_from_slice(&scratch.work);
            if scratch.work.len() <= INLINE_VAL_CAP {
                cache_insert(&mut scratch.cache, key, &scratch.work);
            }
            return;
        }
        self.bpe_merge_into_work(piece, &mut scratch.work);
        out.extend_from_slice(&scratch.work);
    }

    fn bpe_merge_into_work(&self, piece: &[u8], work: &mut Vec<u32>) {
        work.clear();
        for &b in piece {
            if self.has_byte[b as usize] {
                work.push(self.byte_to_id[b as usize]);
            } else if let Some(u) = self.unk_id {
                work.push(u);
            }
        }
        while work.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            let mut best_merged = 0u32;
            for i in 0..(work.len() - 1) {
                if let Some(&(rank, merged)) = self.pair_ranks.get(&pair_key(work[i], work[i + 1]))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_idx = i;
                    best_merged = merged;
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let lt = work[best_idx];
            let rt = work[best_idx + 1];
            let (mut read, mut write, n) = (0, 0, work.len());
            while read < n {
                if read + 1 < n && work[read] == lt && work[read + 1] == rt {
                    work[write] = best_merged;
                    read += 2;
                } else {
                    work[write] = work[read];
                    read += 1;
                }
                write += 1;
            }
            work.truncate(write);
        }
    }
}
