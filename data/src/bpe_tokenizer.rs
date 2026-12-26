use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use hashbrown::HashMap;
use rayon::prelude::*;

pub use crate::bpe_cache::TokenizerConfig;
use crate::bpe_cache::{
    FastMap, INLINE_KEY_CAP, INLINE_VAL_CAP, InlinePieceKey, TLS_BPE, TlsBpeScratch,
    bpe_merge_into_work, cache_insert, merge_chunks, pair_key,
};
use crate::bpe_norm::{
    NormalizerMode, normalize_text, parse_hex_byte_token, parse_hf_tokenizer_json,
};
use crate::bpe_pretok::{bytes_to_gpt2_token, for_each_piece};
use crate::error::{DataLoaderError, Result};
use crate::string_tensor::StringTensor;

static NEXT_TOKENIZER_ID: AtomicU64 = AtomicU64::new(1);
const MAX_MERGE_PIECE_BYTES: usize = 2048;

/// High-throughput Rust Byte-Level BPE tokenizer compatible with
/// Hugging Face `tokenizer.json` and explicit byte-level vocabularies.
#[derive(Clone)]
pub struct FastBPETokenizer {
    id: u64,
    byte_to_id: [u32; 256],
    has_byte: [bool; 256],
    pair_ranks: FastMap<u64, (u32, u32)>,
    vocab_pool: Vec<u8>,
    vocab_spans: Vec<(u32, u16)>,
    token_to_id: HashMap<String, u32>,
    special_tokens: Vec<(String, u32)>,
    special_ids: FastMap<u32, ()>,
    cfg: TokenizerConfig,
}

impl FastBPETokenizer {
    pub fn from_parts(
        vocab: Vec<(Vec<u8>, u32)>,
        merges: Vec<(u32, u32, u32)>,
        special_tokens: Vec<(String, u32)>,
        cfg: TokenizerConfig,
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
            if let Ok(s) = std::str::from_utf8(&raw) {
                if cfg.byte_fallback
                    && let Some(hex_b) = parse_hex_byte_token(s)
                    && !has_byte[hex_b as usize]
                {
                    byte_to_id[hex_b as usize] = id;
                    has_byte[hex_b as usize] = true;
                    tmp_bytes[idx] = vec![hex_b];
                    token_to_id.insert(s.to_owned(), id);
                    continue;
                }
                token_to_id.entry(s.to_owned()).or_insert(id);
            }
            token_to_id.insert(bytes_to_gpt2_token(&raw), id);
            tmp_bytes[idx] = raw;
        }

        let mut special_ids =
            FastMap::with_capacity_and_hasher(special_tokens.len(), Default::default());
        for (st, id) in &special_tokens {
            token_to_id.insert(st.clone(), *id);
            special_ids.insert(*id, ());
            let idx = *id as usize;
            if idx < tmp_bytes.len() && tmp_bytes[idx].is_empty() {
                tmp_bytes[idx] = st.as_bytes().to_vec();
            }
        }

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
        sorted_specials.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        Ok(Self {
            id: NEXT_TOKENIZER_ID.fetch_add(1, Ordering::Relaxed),
            byte_to_id,
            has_byte,
            pair_ranks,
            vocab_pool,
            vocab_spans,
            token_to_id,
            special_tokens: sorted_specials,
            special_ids,
            cfg,
        })
    }

    pub fn from_hf_json_file(
        path: &str,
        normalizer_override: Option<NormalizerMode>,
        lowercase_override: Option<bool>,
        byte_fallback: bool,
        split_digits_override: Option<bool>,
        split_punctuation_override: Option<bool>,
    ) -> Result<Self> {
        let content = fs::read_to_string(path).map_err(|e| {
            DataLoaderError::InvalidConfig(format!("Failed to read tokenizer JSON '{path}': {e}"))
        })?;
        Self::from_hf_json_str(
            &content,
            normalizer_override,
            lowercase_override,
            byte_fallback,
            split_digits_override,
            split_punctuation_override,
        )
    }

    pub fn from_hf_json_str(
        json: &str,
        normalizer_override: Option<NormalizerMode>,
        lowercase_override: Option<bool>,
        byte_fallback: bool,
        split_digits_override: Option<bool>,
        split_punctuation_override: Option<bool>,
    ) -> Result<Self> {
        let p = parse_hf_tokenizer_json(
            json,
            normalizer_override,
            lowercase_override,
            byte_fallback,
            split_digits_override,
            split_punctuation_override,
        )?;
        let cfg = TokenizerConfig {
            pretokenizer: p.pretokenizer,
            normalizer: p.normalizer,
            lowercase: p.lowercase,
            add_prefix_space: p.add_prefix_space,
            byte_fallback: p.byte_fallback,
            split_digits: p.split_digits,
            split_punctuation: p.split_punctuation,
            unk_id: p.unk_id,
            bos_id: None,
            eos_id: None,
        };
        Self::from_parts(p.vocab, p.merges, p.special_tokens, cfg)
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_spans.len()
    }

    #[inline]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    #[inline]
    fn token_bytes(&self, id: u32) -> &[u8] {
        self.vocab_spans.get(id as usize).map_or(&[], |&(o, l)| {
            &self.vocab_pool[o as usize..o as usize + l as usize]
        })
    }

    #[inline]
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        let b = self.token_bytes(id);
        if b.is_empty() {
            None
        } else {
            Some(String::from_utf8_lossy(b).into_owned())
        }
    }

    pub fn encode_into(&self, text: &str, out_ids: &mut Vec<u32>) {
        if let Some(bos) = self.cfg.bos_id {
            out_ids.push(bos);
        }
        if !text.is_empty() {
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
        if let Some(eos) = self.cfg.eos_id {
            out_ids.push(eos);
        }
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

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if skip_special_tokens && self.special_ids.contains_key(&id) {
                continue;
            }
            bytes.extend_from_slice(self.token_bytes(id));
        }
        match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        }
    }

    pub fn decode_batch(&self, batches: &[Vec<u32>], skip_special_tokens: bool) -> Vec<String> {
        batches
            .par_iter()
            .map(|ids| self.decode(ids, skip_special_tokens))
            .collect()
    }

    pub fn decode_flat_to_string_tensor(
        &self,
        flat_ids: &[u32],
        offsets: &[u64],
        skip_special_tokens: bool,
    ) -> Result<StringTensor> {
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
                    self.decode(&flat_ids[start..end], skip_special_tokens)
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
        let norm = normalize_text(text, self.cfg.normalizer, self.cfg.lowercase);
        let seg = norm.as_ref();
        if self.cfg.add_prefix_space && !seg.starts_with(' ') {
            let mut prefixed = String::with_capacity(seg.len() + 1);
            prefixed.push(' ');
            prefixed.push_str(seg);
            for_each_piece(
                &prefixed,
                self.cfg.pretokenizer,
                self.cfg.split_digits,
                self.cfg.split_punctuation,
                |piece| self.encode_piece(piece, scratch, out),
            );
        } else {
            for_each_piece(
                seg,
                self.cfg.pretokenizer,
                self.cfg.split_digits,
                self.cfg.split_punctuation,
                |piece| self.encode_piece(piece, scratch, out),
            );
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
            } else if let Some(u) = self.cfg.unk_id {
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
            bpe_merge_into_work(
                piece,
                &self.has_byte,
                &self.byte_to_id,
                self.cfg.unk_id,
                &self.pair_ranks,
                &mut scratch.work,
            );
            out.extend_from_slice(&scratch.work);
            if scratch.work.len() <= INLINE_VAL_CAP {
                cache_insert(&mut scratch.cache, key, &scratch.work);
            }
            return;
        }
        for chunk in piece.chunks(MAX_MERGE_PIECE_BYTES) {
            bpe_merge_into_work(
                chunk,
                &self.has_byte,
                &self.byte_to_id,
                self.cfg.unk_id,
                &self.pair_ranks,
                &mut scratch.work,
            );
            out.extend_from_slice(&scratch.work);
        }
    }
}
