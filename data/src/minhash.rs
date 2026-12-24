use hashbrown::{HashMap, HashSet};
use rayon::prelude::*;

use crate::minhash_oph::{densify_large, densify_small, fast_bin, for_each_shingle, hash_bands};

pub const DEFAULT_MINHASH_PERMUTATIONS: usize = 64;

#[derive(Debug, Clone)]
pub struct MinHashSignature {
    pub values: Vec<u64>,
    pub is_empty_doc: bool,
}

impl MinHashSignature {
    pub fn compute_char_shingles(text: &str, k: usize, num_perm: usize) -> Self {
        let mut mins = vec![u64::MAX; num_perm];
        if text.is_empty() || num_perm == 0 {
            return Self {
                values: mins,
                is_empty_doc: text.is_empty(),
            };
        }

        if num_perm <= 128 {
            let mut has_mask: u128 = 0;
            for_each_shingle(text, k, |h| {
                let b = fast_bin(h, num_perm);
                let bit = 1u128 << b;
                if (has_mask & bit) == 0 || h < mins[b] {
                    mins[b] = h;
                    has_mask |= bit;
                }
            });
            densify_small(&mut mins, has_mask);
        } else {
            let mut has = vec![false; num_perm];
            let mut any_filled = false;
            for_each_shingle(text, k, |h| {
                let b = fast_bin(h, num_perm);
                if !has[b] || h < mins[b] {
                    mins[b] = h;
                    has[b] = true;
                    any_filled = true;
                }
            });
            densify_large(&mut mins, &has, any_filled);
        }

        Self {
            values: mins,
            is_empty_doc: false,
        }
    }

    pub fn jaccard_similarity(&self, other: &Self) -> f64 {
        if self.is_empty_doc || other.is_empty_doc {
            return if self.is_empty_doc && other.is_empty_doc {
                1.0
            } else {
                0.0
            };
        }
        if self.values.is_empty() || self.values.len() != other.values.len() {
            return 0.0;
        }

        let matches = self
            .values
            .iter()
            .zip(other.values.iter())
            .filter(|(a, b)| a == b)
            .count();

        (matches as f64) / (self.values.len() as f64)
    }
}

/// Selects `(num_bands, rows_per_band)` minimizing `|(1/b)^(1/r) - threshold|` so the
/// LSH S-curve inflection point aligns with the requested Jaccard threshold.
pub fn choose_optimal_lsh_params(num_perm: usize, threshold: f64) -> (usize, usize) {
    let t = threshold.clamp(0.05, 0.99);
    let mut best_b = 1usize;
    let mut best_r = num_perm.max(1);
    let mut best_err = f64::INFINITY;

    for b in 1..=num_perm {
        let r = num_perm / b;
        if r == 0 {
            continue;
        }
        let inflection = (1.0 / (b as f64)).powf(1.0 / (r as f64));
        let err = (inflection - t).abs();
        // Prefer slightly higher coverage (b * r closer to num_perm) on ties.
        if err + 1e-9 < best_err || ((err - best_err).abs() <= 1e-9 && b * r > best_b * best_r) {
            best_err = err;
            best_b = b;
            best_r = r;
        }
    }
    (best_b, best_r)
}

enum LshBucket {
    Single(usize),
    Many(Vec<usize>),
}

impl LshBucket {
    #[inline]
    fn push(&mut self, id: usize) {
        match self {
            LshBucket::Single(first) => {
                *self = LshBucket::Many(vec![*first, id]);
            }
            LshBucket::Many(vec) => vec.push(id),
        }
    }
}

pub struct MinHashDeduplicator {
    threshold: f64,
    k_shingle: usize,
    num_perm: usize,
    num_bands: usize,
    rows_per_band: usize,
    signatures: Vec<MinHashSignature>,
    lsh_bands: Vec<HashMap<u64, LshBucket>>,
}

impl MinHashDeduplicator {
    pub fn new(threshold: f64, k_shingle: usize, num_perm: usize) -> Self {
        let safe_threshold = if threshold.is_nan() {
            0.85
        } else {
            threshold.clamp(0.0, 1.0)
        };
        let n_perm = num_perm.max(8);
        let (num_bands, rows_per_band) = choose_optimal_lsh_params(n_perm, safe_threshold);

        Self {
            threshold: safe_threshold,
            k_shingle: k_shingle.max(1),
            num_perm: n_perm,
            num_bands,
            rows_per_band,
            signatures: Vec::new(),
            lsh_bands: (0..num_bands).map(|_| HashMap::new()).collect(),
        }
    }

    pub fn num_bands(&self) -> usize {
        self.num_bands
    }

    pub fn rows_per_band(&self) -> usize {
        self.rows_per_band
    }

    pub fn compute_signature(&self, text: &str) -> MinHashSignature {
        MinHashSignature::compute_char_shingles(text, self.k_shingle, self.num_perm)
    }

    fn compute_band_hashes(&self, sig: &MinHashSignature) -> Vec<u64> {
        hash_bands(&sig.values, self.num_bands, self.rows_per_band)
    }

    fn max_similarity_with_bands(&self, sig: &MinHashSignature, band_hashes: &[u64]) -> f64 {
        if self.signatures.is_empty() {
            return 0.0;
        }

        if self.signatures.len() <= 128 {
            let mut max_sim = 0.0f64;
            for existing in &self.signatures {
                let sim = sig.jaccard_similarity(existing);
                if sim > max_sim {
                    max_sim = sim;
                    if max_sim >= self.threshold {
                        return max_sim;
                    }
                }
            }
            return max_sim;
        }

        let mut first_cand: Option<usize> = None;
        let mut extra_cands: Option<HashSet<usize>> = None;
        for (b, &bh) in band_hashes.iter().enumerate() {
            if let Some(bucket) = self.lsh_bands[b].get(&bh) {
                let mut record = |id: usize| {
                    if let Some(set) = extra_cands.as_mut() {
                        set.insert(id);
                    } else if let Some(prev) = first_cand {
                        if prev != id {
                            let mut set = HashSet::with_capacity(8);
                            set.insert(prev);
                            set.insert(id);
                            extra_cands = Some(set);
                        }
                    } else {
                        first_cand = Some(id);
                    }
                };
                match bucket {
                    LshBucket::Single(id) => record(*id),
                    LshBucket::Many(ids) => {
                        for &id in ids {
                            record(id);
                        }
                    }
                }
            }
        }

        if let Some(set) = extra_cands {
            let mut max_sim = 0.0f64;
            for cand_id in set {
                if let Some(existing) = self.signatures.get(cand_id) {
                    let sim = sig.jaccard_similarity(existing);
                    if sim > max_sim {
                        max_sim = sim;
                        if max_sim >= self.threshold {
                            return max_sim;
                        }
                    }
                }
            }
            return max_sim;
        }
        if let Some(cand_id) = first_cand
            && let Some(existing) = self.signatures.get(cand_id)
        {
            return sig.jaccard_similarity(existing);
        }
        0.0
    }

    pub fn max_similarity(&self, sig: &MinHashSignature) -> f64 {
        let band_hashes = self.compute_band_hashes(sig);
        self.max_similarity_with_bands(sig, &band_hashes)
    }

    fn insert_if_unique_with_bands(
        &mut self,
        sig: MinHashSignature,
        band_hashes: Vec<u64>,
    ) -> bool {
        if !self.signatures.is_empty() {
            let max_sim = self.max_similarity_with_bands(&sig, &band_hashes);
            if max_sim >= self.threshold {
                return false;
            }
        }

        let doc_id = self.signatures.len();
        for (b, bh) in band_hashes.into_iter().enumerate() {
            self.lsh_bands[b]
                .entry(bh)
                .and_modify(|bucket| bucket.push(doc_id))
                .or_insert(LshBucket::Single(doc_id));
        }
        self.signatures.push(sig);
        true
    }

    pub fn is_unique(&mut self, text: &str) -> bool {
        let sig = self.compute_signature(text);
        let band_hashes = self.compute_band_hashes(&sig);
        self.insert_if_unique_with_bands(sig, band_hashes)
    }

    /// Computes MinHash signatures and LSH band hashes in parallel with Rayon, then filters sequentially.
    pub fn filter_batch(&mut self, texts: &[String]) -> Vec<String> {
        let k = self.k_shingle;
        let num_perm = self.num_perm;
        let num_bands = self.num_bands;
        let rows_per_band = self.rows_per_band;
        let prepared: Vec<(MinHashSignature, Vec<u64>)> = texts
            .par_iter()
            .map(|t| {
                let sig = MinHashSignature::compute_char_shingles(t, k, num_perm);
                let bands = hash_bands(&sig.values, num_bands, rows_per_band);
                (sig, bands)
            })
            .collect();

        let reserve_hint = texts.len().min(1024);
        self.signatures.reserve(reserve_hint);
        for band_map in &mut self.lsh_bands {
            band_map.reserve(reserve_hint);
        }
        let mut out = Vec::with_capacity(texts.len());
        for (text, (sig, bands)) in texts.iter().zip(prepared) {
            if self.insert_if_unique_with_bands(sig, bands) {
                out.push(text.clone());
            }
        }
        out
    }

    /// Owned-input variant avoiding per-document String clones when called from Python.
    pub fn filter_batch_owned(&mut self, texts: Vec<String>) -> Vec<String> {
        let k = self.k_shingle;
        let num_perm = self.num_perm;
        let num_bands = self.num_bands;
        let rows_per_band = self.rows_per_band;
        let prepared: Vec<(MinHashSignature, Vec<u64>)> = texts
            .par_iter()
            .map(|t| {
                let sig = MinHashSignature::compute_char_shingles(t, k, num_perm);
                let bands = hash_bands(&sig.values, num_bands, rows_per_band);
                (sig, bands)
            })
            .collect();

        let reserve_hint = texts.len().min(1024);
        self.signatures.reserve(reserve_hint);
        for band_map in &mut self.lsh_bands {
            band_map.reserve(reserve_hint);
        }
        let mut out = Vec::with_capacity(texts.len());
        for (text, (sig, bands)) in texts.into_iter().zip(prepared) {
            if self.insert_if_unique_with_bands(sig, bands) {
                out.push(text);
            }
        }
        out
    }

    pub fn count(&self) -> usize {
        self.signatures.len()
    }

    pub fn clear(&mut self) {
        self.signatures.clear();
        for band_map in &mut self.lsh_bands {
            band_map.clear();
        }
    }
}
