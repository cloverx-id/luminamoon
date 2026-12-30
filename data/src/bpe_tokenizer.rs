use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use hashbrown::HashMap;
use rayon::prelude::*;

pub use crate::bpe_cache::TokenizerConfig;
use crate::bpe_cache::{
    FastMap, INLINE_KEY_CAP, INLINE_VAL_CAP, InlinePieceKey, TLS_BPE, TlsBpeScratch,
    adaptive_chunk, bpe_merge_into_work, cache_insert, find_next_special, heap_bpe_merge_into_work,
    merge_chunks, pair_key,
};
use crate::bpe_linear::BacktrackBpe;
use crate::bpe_norm::{
    NormalizerMode, normalize_text, parse_hex_byte_token, parse_hf_tokenizer_json,
    validate_vocab_span_slots,
};
use crate::bpe_pretok::{bytes_to_gpt2_token, for_each_piece};
use crate::error::{DataLoaderError, Result};
use crate::string_tensor::StringTensor;

static NEXT_TOKENIZER_ID: AtomicU64 = AtomicU64::new(1);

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
    merges_list: Vec<(u32, u32, u32)>,
    token_to_id: HashMap<String, u32>,
    special_tokens: Vec<(String, u32)>,
    special_ids: FastMap<u32, ()>,
    linear_bpe: Option<Arc<BacktrackBpe>>,
    cfg: TokenizerConfig,
}

impl FastBPETokenizer {
    pub fn from_parts(
        vocab: Vec<(Vec<u8>, u32)>,
        merges: Vec<(u32, u32, u32)>,
        special_tokens: Vec<(String, u32)>,
        cfg: TokenizerConfig,
    ) -> Result<Self> {
        let ranked = merges
            .into_iter()
            .enumerate()
            .map(|(r, (l, ri, m))| (l, ri, r as u32, m))
            .collect();
        Self::from_parts_ranked(vocab, ranked, special_tokens, cfg)
    }

    pub fn from_parts_ranked(
        vocab: Vec<(Vec<u8>, u32)>,
        ranked_merges: Vec<(u32, u32, u32, u32)>,
        special_tokens: Vec<(String, u32)>,
        cfg: TokenizerConfig,
    ) -> Result<Self> {
        let span_slots = validate_vocab_span_slots(&vocab, &special_tokens)?;
        let mut tmp_bytes = vec![Vec::new(); span_slots];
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
            let len = tok.len().min(u16::MAX as usize) as u16;
            vocab_spans.push((vocab_pool.len() as u32, len));
            vocab_pool.extend_from_slice(&tok[..len as usize]);
        }

        let mut pair_ranks =
            FastMap::with_capacity_and_hasher(ranked_merges.len(), Default::default());
        let mut merges_list = Vec::with_capacity(ranked_merges.len());
        let mut standard_ranks = true;
        for (idx, (l, r, rank, merged)) in ranked_merges.into_iter().enumerate() {
            if rank as usize != idx {
                standard_ranks = false;
            }
            pair_ranks.entry(pair_key(l, r)).or_insert((rank, merged));
            merges_list.push((l, r, merged));
        }

        let linear_bpe = standard_ranks
            .then(|| {
                BacktrackBpe::try_build(
                    &vocab_pool,
                    &vocab_spans,
                    &byte_to_id,
                    &has_byte,
                    &merges_list,
                )
            })
            .flatten()
            .map(Arc::new);

        let mut sorted_specials = special_tokens;
        sorted_specials.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        Ok(Self {
            id: NEXT_TOKENIZER_ID.fetch_add(1, Ordering::Relaxed),
            byte_to_id,
            has_byte,
            pair_ranks,
            vocab_pool,
            vocab_spans,
            merges_list,
            token_to_id,
            special_tokens: sorted_specials,
            special_ids,
            linear_bpe,
            cfg,
        })
    }

    pub fn from_hf_json_file(
        path: &str,
        norm: Option<NormalizerMode>,
        lower: Option<bool>,
        byte_fb: bool,
        split_d: Option<bool>,
        split_p: Option<bool>,
    ) -> Result<Self> {
        let s = fs::read_to_string(path).map_err(|e| {
            DataLoaderError::InvalidConfig(format!("Failed to read tokenizer JSON '{path}': {e}"))
        })?;
        Self::from_hf_json_str(&s, norm, lower, byte_fb, split_d, split_p)
    }

    pub fn from_hf_json_str(
        json: &str,
        norm: Option<NormalizerMode>,
        lower: Option<bool>,
        byte_fb: bool,
        split_d: Option<bool>,
        split_p: Option<bool>,
    ) -> Result<Self> {
        let p = parse_hf_tokenizer_json(json, norm, lower, byte_fb, split_d, split_p)?;
        let cfg = p.to_config();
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
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        let b = self.token_bytes(id);
        (!b.is_empty()).then(|| String::from_utf8_lossy(b).into_owned())
    }
    pub fn config(&self) -> TokenizerConfig {
        self.cfg
    }
    pub fn special_tokens_slice(&self) -> &[(String, u32)] {
        &self.special_tokens
    }
    pub fn merges_slice(&self) -> &[(u32, u32, u32)] {
        &self.merges_list
    }
    pub fn token_bytes_pub(&self, id: u32) -> &[u8] {
        self.token_bytes(id)
    }
    pub fn uses_linear_bpe(&self) -> bool {
        self.linear_bpe.is_some()
    }
    pub fn encode_piece_standalone(&self, piece: &[u8], out: &mut Vec<u32>) {
        TLS_BPE.with(|cell| {
            let mut s = cell.borrow_mut();
            s.reset_for(self.id);
            self.encode_piece(piece, &mut s, out);
        });
    }

    pub fn encode_into(&self, text: &str, out_ids: &mut Vec<u32>) {
        if let Some(bos) = self.cfg.bos_id {
            out_ids.push(bos);
        }
        if !text.is_empty() {
            TLS_BPE.with(|cell| {
                let mut scratch = cell.borrow_mut();
                scratch.reset_for(self.id);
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

    fn encode_range_flat<'a, F>(&self, n: usize, avg: usize, get: F) -> (Vec<u32>, Vec<u64>)
    where
        F: Fn(usize) -> &'a str + Sync,
    {
        if n == 0 {
            return (Vec::new(), vec![0]);
        }
        let chunk = adaptive_chunk(n, avg);
        let chunks = (0..n.div_ceil(chunk))
            .into_par_iter()
            .map(|c| {
                let (s, e) = (c * chunk, ((c + 1) * chunk).min(n));
                let (mut ids, mut lens) =
                    (Vec::with_capacity((e - s) * 64), Vec::with_capacity(e - s));
                for i in s..e {
                    let b = ids.len();
                    self.encode_into(get(i), &mut ids);
                    lens.push((ids.len() - b) as u32);
                }
                (ids, lens)
            })
            .collect();
        merge_chunks(chunks, n)
    }

    pub fn encode_batch_flat(&self, texts: &[&str]) -> (Vec<u32>, Vec<u64>) {
        let s_n = texts.len().clamp(1, 8);
        let avg = texts.iter().take(s_n).map(|s| s.len()).sum::<usize>() / s_n;
        self.encode_range_flat(texts.len(), avg, |i| texts[i])
    }

    pub fn encode_string_tensor_flat(&self, st: &StringTensor) -> (Vec<u32>, Vec<u64>) {
        let s_n = st.len().clamp(1, 8);
        let avg = st
            .views()
            .iter()
            .take(s_n)
            .map(|v| v.len() as usize)
            .sum::<usize>()
            / s_n;
        self.encode_range_flat(st.len(), avg, |i| st.get(i).unwrap_or(""))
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
            if !(skip_special_tokens && self.special_ids.contains_key(&id)) {
                bytes.extend_from_slice(self.token_bytes(id));
            }
        }
        String::from_utf8(bytes)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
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
        let docs: Vec<String> = (0..offsets.len() - 1)
            .into_par_iter()
            .map(|i| {
                let (s, e) = (
                    (offsets[i] as usize).min(flat_ids.len()),
                    (offsets[i + 1] as usize).min(flat_ids.len()),
                );
                if s >= e {
                    String::new()
                } else {
                    self.decode(&flat_ids[s..e], skip_special_tokens)
                }
            })
            .collect();
        StringTensor::try_from_strings(docs)
    }

    fn encode_with_specials(&self, text: &str, scratch: &mut TlsBpeScratch, out: &mut Vec<u32>) {
        let mut cursor = 0;
        while cursor < text.len() {
            if let Some((pos, len, sid)) = find_next_special(text, cursor, &self.special_tokens) {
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
        let owned = (self.cfg.add_prefix_space && !seg.starts_with(' ')).then(|| format!(" {seg}"));
        let target = owned.as_deref().unwrap_or(seg);
        for_each_piece(
            target,
            self.cfg.pretokenizer,
            self.cfg.split_digits,
            self.cfg.split_punctuation,
            |piece| self.encode_piece(piece, scratch, out),
        );
    }

    #[inline]
    fn merge_into(&self, piece: &[u8], work: &mut Vec<u32>, use_short: bool) {
        let f = if use_short && self.linear_bpe.is_some() {
            bpe_merge_into_work
        } else {
            heap_bpe_merge_into_work
        };
        f(
            piece,
            &self.has_byte,
            &self.byte_to_id,
            self.cfg.unk_id,
            &self.pair_ranks,
            work,
        );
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
                let (l, r) = (
                    self.byte_to_id[piece[0] as usize],
                    self.byte_to_id[piece[1] as usize],
                );
                let toks: &[u32] = match self.pair_ranks.get(&pair_key(l, r)) {
                    Some(&(_, m)) => &[m],
                    None => &[l, r],
                };
                out.extend_from_slice(toks);
                cache_insert(&mut scratch.cache, key, toks);
                return;
            }
            self.merge_into(piece, &mut scratch.work, true);
            out.extend_from_slice(&scratch.work);
            if scratch.work.len() <= INLINE_VAL_CAP {
                cache_insert(&mut scratch.cache, key, &scratch.work);
            }
            return;
        }
        if let Some(ref lin) = self.linear_bpe
            && lin.encode_into(
                piece,
                &mut scratch.valid_bits,
                &mut scratch.pair_cache,
                &mut scratch.work,
            )
        {
            out.extend_from_slice(&scratch.work);
            return;
        }
        self.merge_into(piece, &mut scratch.work, false);
        out.extend_from_slice(&scratch.work);
    }
}
