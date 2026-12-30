//! High-throughput Rust SentencePiece / Unigram LM tokenizer operating directly
//! over `StringTensor` with Double-Array Trie Viterbi DP, FFBS subword regularization,
//! `.model` Proto2 & HF `tokenizer.json` compatibility, and lossless `<0xXX>` decoding.

use std::fs;
use std::sync::Arc;

use hashbrown::HashMap;
use rayon::prelude::*;

use crate::error::{DataLoaderError, Result};
use crate::string_tensor::StringTensor;
use crate::unigram_json::{
    decode_unigram_ids, export_hf_unigram_json, find_next_special, normalize_unigram_text,
    parse_hf_unigram_json, split_for_digits,
};
use crate::unigram_proto::{
    PieceType, UnigramConfig, UnigramPiece, encode_spm_model_bytes, parse_hex_byte_piece,
    parse_spm_model_bytes,
};
use crate::unigram_trie::{TLS_UNIGRAM, TlsUnigramScratch, UnigramTrie};

/// SentencePiece / Unigram LM tokenizer operating over `str` and `StringTensor`.
#[derive(Clone)]
pub struct UnigramTokenizer {
    pieces: Arc<Vec<UnigramPiece>>,
    trie: Arc<UnigramTrie>,
    token_to_id: Arc<HashMap<String, u32>>,
    byte_to_id: [Option<u32>; 256],
    byte_value: Arc<Vec<Option<u8>>>,
    special_tokens: Arc<Vec<(String, u32)>>,
    is_special: Arc<Vec<bool>>,
    cfg: UnigramConfig,
}

impl UnigramTokenizer {
    pub fn from_parts(pieces: Vec<UnigramPiece>, cfg: UnigramConfig) -> Result<Self> {
        if pieces.is_empty() {
            return Err(DataLoaderError::InvalidConfig(
                "UnigramTokenizer requires a non-empty vocabulary".into(),
            ));
        }
        if pieces.iter().any(|p| !p.score.is_finite()) {
            return Err(DataLoaderError::InvalidConfig(
                "UnigramTokenizer piece has non-finite score".into(),
            ));
        }
        let n = pieces.len();
        if [cfg.unk_id, cfg.bos_id, cfg.eos_id, cfg.pad_id]
            .into_iter()
            .flatten()
            .any(|id| id as usize >= n)
        {
            return Err(DataLoaderError::InvalidConfig(format!(
                "UnigramTokenizer control id out of range for vocab size {n}"
            )));
        }
        let trie = Arc::new(UnigramTrie::build(&pieces));
        let mut token_to_id = HashMap::with_capacity(pieces.len());
        let mut byte_to_id = [None; 256];
        let mut byte_value = vec![None; pieces.len()];
        let mut special_tokens = Vec::new();
        let mut is_special = vec![false; pieces.len()];

        for (idx, p) in pieces.iter().enumerate() {
            let id = idx as u32;
            token_to_id.entry(p.piece.clone()).or_insert(id);
            if p.kind == PieceType::Byte
                && let Some(b) = parse_hex_byte_piece(&p.piece)
            {
                byte_to_id[b as usize] = Some(id);
                byte_value[idx] = Some(b);
            }
            if matches!(p.kind, PieceType::Control | PieceType::Unknown) {
                is_special[idx] = true;
                if !p.piece.is_empty() {
                    special_tokens.push((p.piece.clone(), id));
                }
            }
        }
        special_tokens.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));

        Ok(Self {
            pieces: Arc::new(pieces),
            trie,
            token_to_id: Arc::new(token_to_id),
            byte_to_id,
            byte_value: Arc::new(byte_value),
            special_tokens: Arc::new(special_tokens),
            is_special: Arc::new(is_special),
            cfg,
        })
    }

    pub fn from_spm_model_bytes(buf: &[u8]) -> Result<Self> {
        let parsed = parse_spm_model_bytes(buf)?;
        Self::from_parts(parsed.pieces, parsed.cfg)
    }

    pub fn from_spm_model_file(path: &str) -> Result<Self> {
        let b = fs::read(path).map_err(|e| {
            DataLoaderError::InvalidConfig(format!("Failed to read .model '{path}': {e}"))
        })?;
        Self::from_spm_model_bytes(&b)
    }
    pub fn to_spm_model_bytes(&self) -> Vec<u8> {
        encode_spm_model_bytes(&self.pieces, self.cfg)
    }
    pub fn from_hf_json_str(json: &str) -> Result<Self> {
        let parsed = parse_hf_unigram_json(json)?;
        Self::from_parts(parsed.pieces, parsed.cfg)
    }
    pub fn from_hf_json_file(path: &str) -> Result<Self> {
        let s = fs::read_to_string(path).map_err(|e| {
            DataLoaderError::InvalidConfig(format!("Failed to read tokenizer JSON '{path}': {e}"))
        })?;
        Self::from_hf_json_str(&s)
    }
    pub fn to_hf_json_str(&self) -> Result<String> {
        export_hf_unigram_json(&self.pieces, self.cfg)
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }
    #[inline]
    pub fn config(&self) -> UnigramConfig {
        self.cfg
    }
    #[inline]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }
    #[inline]
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.pieces.get(id as usize).map(|p| p.piece.as_str())
    }
    #[inline]
    pub fn id_to_score(&self, id: u32) -> Option<f64> {
        self.pieces.get(id as usize).map(|p| p.score)
    }

    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
        if let Some(bos) = self.cfg.bos_id {
            out.push(bos);
        }
        if !text.is_empty() {
            TLS_UNIGRAM.with(|cell| {
                let mut scratch = cell.borrow_mut();
                self.encode_with_specials(text, &mut scratch, out, None);
            });
        }
        if let Some(eos) = self.cfg.eos_id {
            out.push(eos);
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity((text.len() / 4).max(8));
        self.encode_into(text, &mut out);
        out
    }

    /// Encodes `text` returning `(token_ids, byte_offsets)` over the normalized stream.
    pub fn encode_with_offsets(&self, text: &str) -> (Vec<u32>, Vec<(usize, usize)>) {
        let mut out = Vec::with_capacity((text.len() / 4).max(8));
        let mut spans = Vec::with_capacity((text.len() / 4).max(8));
        if let Some(bos) = self.cfg.bos_id {
            out.push(bos);
            spans.push((0, 0));
        }
        let mut norm_end = 0usize;
        if !text.is_empty() {
            TLS_UNIGRAM.with(|cell| {
                let mut scratch = cell.borrow_mut();
                norm_end =
                    self.encode_with_specials(text, &mut scratch, &mut out, Some(&mut spans));
            });
        }
        if let Some(eos) = self.cfg.eos_id {
            out.push(eos);
            spans.push((norm_end, norm_end));
        }
        (out, spans)
    }

    /// Kudo (2018) Subword Regularization using Forward-Filtering Backward-Sampling (FFBS).
    pub fn sample_encode(&self, text: &str, alpha: f64, seed: u64) -> Result<Vec<u32>> {
        if !alpha.is_finite() || alpha < 0.0 {
            return Err(DataLoaderError::InvalidConfig(format!(
                "sample_encode alpha must be finite and >= 0.0, got {alpha}"
            )));
        }
        let mut out = Vec::with_capacity((text.len() / 4).max(8));
        if let Some(bos) = self.cfg.bos_id {
            out.push(bos);
        }
        if !text.is_empty() {
            TLS_UNIGRAM.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let mut cursor = 0usize;
                let mut step = 0u64;
                while cursor < text.len() {
                    if let Some((pos, len, sid)) =
                        find_next_special(text, cursor, &self.special_tokens)
                    {
                        if pos > cursor {
                            self.sample_plain(
                                &text[cursor..pos],
                                alpha,
                                seed,
                                &mut step,
                                &mut scratch,
                                &mut out,
                            );
                        }
                        out.push(sid);
                        cursor = pos + len;
                    } else {
                        self.sample_plain(
                            &text[cursor..],
                            alpha,
                            seed,
                            &mut step,
                            &mut scratch,
                            &mut out,
                        );
                        break;
                    }
                }
            });
        }
        if let Some(eos) = self.cfg.eos_id {
            out.push(eos);
        }
        Ok(out)
    }

    fn sample_plain(
        &self,
        text: &str,
        alpha: f64,
        seed: u64,
        step: &mut u64,
        scratch: &mut TlsUnigramScratch,
        out: &mut Vec<u32>,
    ) {
        let norm = normalize_unigram_text(text, self.cfg);
        for seg in split_for_digits(&norm, self.cfg.split_digits) {
            *step += 1;
            self.trie.ffbs_sample(
                seg,
                alpha,
                seed.wrapping_add(step.wrapping_mul(0x9E37_79B9)),
                self.cfg.byte_fallback,
                &self.byte_to_id,
                self.cfg.unk_id,
                scratch,
                out,
            );
        }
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
        let min_chunk = if avg >= 512 { 1 } else { 16 };
        let chunk = (n / (rayon::current_num_threads() * 4).max(1)).max(min_chunk);
        let chunks: Vec<(Vec<u32>, Vec<u32>)> = (0..n.div_ceil(chunk))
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
        let total_toks: usize = chunks.iter().map(|(ids, _)| ids.len()).sum();
        let mut flat = Vec::with_capacity(total_toks);
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0u64);
        for (ids, lens) in chunks {
            flat.extend_from_slice(&ids);
            let mut cur = *offsets.last().unwrap();
            for l in lens {
                cur += l as u64;
                offsets.push(cur);
            }
        }
        (flat, offsets)
    }

    pub fn encode_batch_flat(&self, texts: &[&str]) -> (Vec<u32>, Vec<u64>) {
        let s_n = texts.len().clamp(1, 8);
        let avg = texts.iter().take(s_n).map(|s| s.len()).sum::<usize>() / s_n;
        self.encode_range_flat(texts.len(), avg, |i| texts[i])
    }

    pub fn encode_string_tensor(&self, st: &StringTensor) -> Vec<Vec<u32>> {
        (0..st.len())
            .into_par_iter()
            .map(|i| self.encode(st.get(i).unwrap_or("")))
            .collect()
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

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        decode_unigram_ids(
            ids,
            &self.pieces,
            &self.is_special,
            &self.byte_value,
            self.cfg,
            skip_special_tokens,
        )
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

    fn encode_with_specials(
        &self,
        text: &str,
        scratch: &mut TlsUnigramScratch,
        out: &mut Vec<u32>,
        mut spans: Option<&mut Vec<(usize, usize)>>,
    ) -> usize {
        let mut cursor = 0usize;
        let mut norm_cursor = 0usize;
        while cursor < text.len() {
            if let Some((pos, len, sid)) = find_next_special(text, cursor, &self.special_tokens) {
                if pos > cursor {
                    norm_cursor = self.encode_plain(
                        &text[cursor..pos],
                        norm_cursor,
                        scratch,
                        out,
                        spans.as_deref_mut(),
                    );
                }
                out.push(sid);
                if let Some(sp) = spans.as_deref_mut() {
                    sp.push((norm_cursor, norm_cursor + len));
                }
                norm_cursor += len;
                cursor = pos + len;
            } else {
                norm_cursor = self.encode_plain(
                    &text[cursor..],
                    norm_cursor,
                    scratch,
                    out,
                    spans.as_deref_mut(),
                );
                break;
            }
        }
        norm_cursor
    }

    fn encode_plain(
        &self,
        text: &str,
        base_offset: usize,
        scratch: &mut TlsUnigramScratch,
        out: &mut Vec<u32>,
        mut spans: Option<&mut Vec<(usize, usize)>>,
    ) -> usize {
        let norm = normalize_unigram_text(text, self.cfg);
        let mut seg_off = base_offset;
        for seg in split_for_digits(&norm, self.cfg.split_digits) {
            self.trie.viterbi_encode(
                seg,
                self.cfg.byte_fallback,
                &self.byte_to_id,
                self.cfg.unk_id,
                seg_off,
                scratch,
                out,
                spans.as_deref_mut(),
            );
            seg_off += seg.len();
        }
        seg_off
    }
}

#[cfg(test)]
#[path = "unigram_tests.rs"]
mod tests;
