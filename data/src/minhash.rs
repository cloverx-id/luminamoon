use hashbrown::{HashMap, HashSet};
use rayon::prelude::*;

use crate::minhash_oph::{
    CandRef, IdentityBuildHasher, LshBucket, compute_oph_small, densify_large, fast_bin,
    for_each_shingle, hash_bands, hash_bands_into, probe_single_band,
};
use crate::string_tensor::StringTensor;

pub const DEFAULT_MINHASH_PERMUTATIONS: usize = 64;

#[derive(Debug, Clone)]
pub struct MinHashSignature {
    pub values: Vec<u64>,
    pub is_empty_doc: bool,
}

impl MinHashSignature {
    pub fn compute_char_shingles(text: &str, k: usize, num_perm: usize) -> Self {
        if text.is_empty() || num_perm == 0 {
            return Self {
                values: vec![u64::MAX; num_perm],
                is_empty_doc: text.is_empty(),
            };
        }

        let mins = if num_perm <= 128 {
            compute_oph_small(text, k, num_perm)
        } else {
            let mut mins = vec![u64::MAX; num_perm];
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
            mins
        };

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

pub struct MinHashDeduplicator {
    threshold: f64,
    k_shingle: usize,
    num_perm: usize,
    num_bands: usize,
    rows_per_band: usize,
    signatures: Vec<MinHashSignature>,
    lsh_bands: Vec<HashMap<u64, LshBucket, IdentityBuildHasher>>,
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
            lsh_bands: (0..num_bands)
                .map(|_| HashMap::with_hasher(IdentityBuildHasher::default()))
                .collect(),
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

    /// Parallel OPH hashing + parallel per-band LSH probing/insertion returning a keep-mask.
    fn dedup_batch_keep_mask<'a, F>(&mut self, n: usize, get_text: F) -> Vec<bool>
    where
        F: Fn(usize) -> &'a str + Sync,
    {
        if n == 0 {
            return Vec::new();
        }
        let mut keep = vec![false; n];
        if self.threshold <= 0.0 {
            if self.signatures.is_empty() {
                keep[0] = self.is_unique(get_text(0));
            }
            return keep;
        }
        if n < 64 || self.signatures.len() + n <= 128 {
            for (i, slot) in keep.iter_mut().enumerate() {
                *slot = self.is_unique(get_text(i));
            }
            return keep;
        }

        // Phase 1: Parallel OPH signatures and flat band hashes for all N docs.
        let k = self.k_shingle;
        let num_perm = self.num_perm;
        let num_bands = self.num_bands;
        let rows_per_band = self.rows_per_band;

        let mut all_bands = vec![0u64; n * num_bands];
        let sigs: Vec<MinHashSignature> = all_bands
            .par_chunks_exact_mut(num_bands)
            .enumerate()
            .map(|(i, band_out)| {
                let sig = MinHashSignature::compute_char_shingles(get_text(i), k, num_perm);
                hash_bands_into(&sig.values, num_bands, rows_per_band, band_out);
                sig
            })
            .collect();

        // Phase 2: Parallel per-band probe against existing LSH tables and earlier batch items.
        let per_band_cands: Vec<Vec<(usize, CandRef)>> = self
            .lsh_bands
            .par_iter()
            .enumerate()
            .map(|(b, band_map)| probe_single_band(band_map, &all_bands, b, n, num_bands))
            .collect();

        // Phase 3: Signature Jaccard verification only for documents with at least one band hit.
        let any_hits = per_band_cands.iter().any(|v| !v.is_empty());
        let mut keep_rem = vec![true; n];
        if any_hits {
            let mut cands: Vec<Vec<CandRef>> = vec![Vec::new(); n];
            for band_pairs in per_band_cands {
                for (local_i, cand) in band_pairs {
                    cands[local_i].push(cand);
                }
            }
            // Tracks docs that collided on a band hash in this batch yet survived (sim < threshold),
            // preserving sequential is_unique() parity without O(N^2) overhead on identical duplicates.
            let mut extra_kept: hashbrown::HashMap<(usize, u64), Vec<usize>> =
                hashbrown::HashMap::new();
            for local_i in 0..n {
                if cands[local_i].is_empty() {
                    continue;
                }
                let sig = &sigs[local_i];
                for &raw_cand in &cands[local_i] {
                    let sim = match raw_cand {
                        CandRef::Existing(eid) => self
                            .signatures
                            .get(eid)
                            .map_or(0.0, |s| sig.jaccard_similarity(s)),
                        CandRef::Batch(prev_j) => {
                            // Dropped docs are never inserted into LSH buckets in sequential mode.
                            if !keep_rem[prev_j] {
                                continue;
                            }
                            sig.jaccard_similarity(&sigs[prev_j])
                        }
                    };
                    if sim >= self.threshold {
                        keep_rem[local_i] = false;
                        break;
                    }
                }
                if keep_rem[local_i] && !extra_kept.is_empty() {
                    'extra: for b in 0..num_bands {
                        let bh = all_bands[local_i * num_bands + b];
                        if let Some(prev_list) = extra_kept.get(&(b, bh)) {
                            for &prev_kept in prev_list {
                                if sig.jaccard_similarity(&sigs[prev_kept]) >= self.threshold {
                                    keep_rem[local_i] = false;
                                    break 'extra;
                                }
                            }
                        }
                    }
                }
                if keep_rem[local_i] {
                    for b in 0..num_bands {
                        let bh = all_bands[local_i * num_bands + b];
                        extra_kept.entry((b, bh)).or_default().push(local_i);
                    }
                }
            }
        }

        // Phase 4: Commit kept signatures and insert into all LSH band tables in parallel.
        let base_id = self.signatures.len();
        let kept_count = keep_rem.iter().filter(|&&k_flag| k_flag).count();
        self.signatures.reserve(kept_count);
        let mut kept_pairs: Vec<(usize, usize)> = Vec::with_capacity(kept_count);
        for (local_i, (sig, &kept)) in sigs.into_iter().zip(keep_rem.iter()).enumerate() {
            keep[local_i] = kept;
            if kept {
                let doc_id = base_id + kept_pairs.len();
                kept_pairs.push((local_i, doc_id));
                self.signatures.push(sig);
            }
        }
        if !kept_pairs.is_empty() {
            self.lsh_bands
                .par_iter_mut()
                .enumerate()
                .for_each(|(b, band_map)| {
                    band_map.reserve(kept_pairs.len());
                    for &(local_i, doc_id) in &kept_pairs {
                        let bh = all_bands[local_i * num_bands + b];
                        band_map
                            .entry(bh)
                            .and_modify(|bucket| bucket.push(doc_id))
                            .or_insert(LshBucket::Single(doc_id));
                    }
                });
        }
        keep
    }

    /// Computes MinHash signatures and LSH band hashes in parallel with Rayon, then filters.
    pub fn filter_batch(&mut self, texts: &[String]) -> Vec<String> {
        let keep = self.dedup_batch_keep_mask(texts.len(), |i| texts[i].as_str());
        texts
            .iter()
            .zip(keep)
            .filter(|&(_, k)| k)
            .map(|(t, _)| t.clone())
            .collect()
    }

    /// Owned-input variant avoiding per-document String clones when called from Python.
    pub fn filter_batch_owned(&mut self, texts: Vec<String>) -> Vec<String> {
        let keep = self.dedup_batch_keep_mask(texts.len(), |i| texts[i].as_str());
        texts
            .into_iter()
            .zip(keep)
            .filter_map(|(t, k)| k.then_some(t))
            .collect()
    }

    /// Zero-copy `StringTensor` deduplication sharing the original backing buffers.
    pub fn filter_string_tensor(&mut self, tensor: &StringTensor) -> StringTensor {
        let views = tensor.views();
        let buffers = tensor.buffers();
        let keep = self.dedup_batch_keep_mask(views.len(), |i| views[i].as_str(buffers));
        let kept_views = views
            .iter()
            .zip(keep)
            .filter_map(|(&v, k)| k.then_some(v))
            .collect();
        StringTensor {
            views: kept_views,
            buffers: buffers.to_vec(),
        }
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
