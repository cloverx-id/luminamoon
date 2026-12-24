use std::hash::{BuildHasherDefault, Hasher};

use xxhash_rust::xxh3::xxh3_64;

const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// Zero-overhead identity hasher for pre-mixed 64-bit LSH band hashes.
#[derive(Default)]
pub(crate) struct IdentityU64Hasher(u64);

impl Hasher for IdentityU64Hasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        self.0 = xxh3_64(bytes);
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

pub(crate) type IdentityBuildHasher = BuildHasherDefault<IdentityU64Hasher>;

#[inline(always)]
pub(crate) fn mix64(mut z: u64) -> u64 {
    z ^= z >> 33;
    z = z.wrapping_mul(0xff51_afd7_ed55_8ccd);
    z ^= z >> 33;
    z = z.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    z ^= z >> 33;
    z
}

#[inline(always)]
pub(crate) fn fast_shingle_mix(word: u64, len_seed: u64) -> u64 {
    let mut h = (word ^ len_seed).wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

#[inline(always)]
pub(crate) fn hash_shingle_slice(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    if len <= 8 {
        let mut buf = [0u8; 8];
        buf[..len].copy_from_slice(bytes);
        let word = u64::from_le_bytes(buf);
        fast_shingle_mix(word, (len as u64).wrapping_mul(GOLDEN_GAMMA))
    } else {
        xxh3_64(bytes)
    }
}

#[inline(always)]
pub(crate) fn fast_bin(h: u64, num_perm: usize) -> usize {
    (((h as u128) * (num_perm as u128)) >> 64) as usize
}

/// Optimal Densified One-Permutation Hashing (Shrivastava 2017): O(L + P) instead of O(L * P).
pub(crate) fn densify_small(mins: &mut [u64], has_mask: u128) {
    let num_perm = mins.len();
    let full_mask = if num_perm == 128 {
        u128::MAX
    } else {
        (1u128 << num_perm) - 1
    };
    if has_mask == 0 || has_mask == full_mask {
        return;
    }
    let mut orig = [u64::MAX; 128];
    orig[..num_perm].copy_from_slice(mins);
    for (b, slot) in mins.iter_mut().enumerate() {
        if ((has_mask >> b) & 1) == 0 {
            let mut attempt: u64 = 1;
            loop {
                let src = fast_bin(mix64(((b as u64) << 32) | attempt), num_perm);
                if ((has_mask >> src) & 1) != 0 {
                    *slot = mix64(orig[src] ^ attempt.wrapping_mul(GOLDEN_GAMMA));
                    break;
                }
                attempt = attempt.wrapping_add(1);
            }
        }
    }
}

pub(crate) fn densify_large(mins: &mut [u64], has: &[bool], any_filled: bool) {
    if !any_filled {
        return;
    }
    let num_perm = mins.len();
    if has.iter().all(|&f| f) {
        return;
    }
    let orig = mins.to_vec();
    for (b, slot) in mins.iter_mut().enumerate() {
        if !has[b] {
            let mut attempt: u64 = 1;
            loop {
                let src = fast_bin(mix64(((b as u64) << 32) | attempt), num_perm);
                if has[src] {
                    *slot = mix64(orig[src] ^ attempt.wrapping_mul(GOLDEN_GAMMA));
                    break;
                }
                attempt = attempt.wrapping_add(1);
            }
        }
    }
}

#[inline]
pub(crate) fn for_each_shingle(text: &str, k: usize, mut on_hash: impl FnMut(u64)) {
    if text.is_ascii() {
        let raw = text.as_bytes();
        if raw.is_empty() {
            return;
        }
        let ek = k.min(raw.len()).max(1);
        if ek <= 8 {
            let mask = if ek == 8 {
                u64::MAX
            } else {
                (1u64 << (ek * 8)) - 1
            };
            let len_seed = (ek as u64).wrapping_mul(GOLDEN_GAMMA);
            let total = raw.len() - ek + 1;
            let fast_end = raw.len().saturating_sub(7).min(total);
            for win in raw[..fast_end + 7.min(raw.len().saturating_sub(fast_end))]
                .windows(8)
                .take(fast_end)
            {
                let word = u64::from_le_bytes([
                    win[0], win[1], win[2], win[3], win[4], win[5], win[6], win[7],
                ]) & mask;
                on_hash(fast_shingle_mix(word, len_seed));
            }
            for i in fast_end..total {
                let mut buf = [0u8; 8];
                buf[..ek].copy_from_slice(&raw[i..i + ek]);
                on_hash(fast_shingle_mix(u64::from_le_bytes(buf), len_seed));
            }
        } else {
            for bytes in raw.windows(ek) {
                on_hash(xxh3_64(bytes));
            }
        }
        return;
    }

    let mut start_iter = text.char_indices().map(|(idx, _)| idx);
    let mut end_iter = text.char_indices().map(|(idx, _)| idx);
    let ek = k.max(1);
    for _ in 0..ek {
        if end_iter.next().is_none() {
            on_hash(hash_shingle_slice(text.as_bytes()));
            return;
        }
    }
    let raw = text.as_bytes();
    if let Some(mut start_b) = start_iter.next() {
        for end_b in end_iter {
            on_hash(hash_shingle_slice(&raw[start_b..end_b]));
            if let Some(next_start) = start_iter.next() {
                start_b = next_start;
            }
        }
        on_hash(hash_shingle_slice(&raw[start_b..]));
    }
}

/// Branchless stack-backed OPH for `1..=128` permutations (`u64::MAX` marks empty bins).
#[inline]
pub(crate) fn compute_oph_small(text: &str, k: usize, num_perm: usize) -> Vec<u64> {
    let mut mins = [u64::MAX; 128];
    if num_perm > 1 && num_perm.is_power_of_two() {
        let shift = 64 - num_perm.trailing_zeros();
        for_each_shingle(text, k, |raw_h| {
            let h = if raw_h == u64::MAX {
                u64::MAX - 1
            } else {
                raw_h
            };
            let b = (h >> shift) as usize;
            mins[b] = mins[b].min(h);
        });
    } else {
        for_each_shingle(text, k, |raw_h| {
            let h = if raw_h == u64::MAX {
                u64::MAX - 1
            } else {
                raw_h
            };
            let b = fast_bin(h, num_perm);
            mins[b] = mins[b].min(h);
        });
    }
    let mut has_mask: u128 = 0;
    for (b, &m) in mins[..num_perm].iter().enumerate() {
        if m != u64::MAX {
            has_mask |= 1u128 << b;
        }
    }
    densify_small(&mut mins[..num_perm], has_mask);
    mins[..num_perm].to_vec()
}

#[inline(always)]
pub(crate) fn hash_band_slice(slice: &[u64]) -> u64 {
    let mut acc = (slice.len() as u64).wrapping_mul(GOLDEN_GAMMA);
    for &v in slice {
        acc = mix64(acc ^ v.wrapping_mul(GOLDEN_GAMMA));
    }
    acc
}

pub(crate) fn hash_bands_into(
    values: &[u64],
    num_bands: usize,
    rows_per_band: usize,
    out: &mut [u64],
) {
    for (b, slot) in out.iter_mut().enumerate().take(num_bands) {
        let start = b * rows_per_band;
        let end = (start + rows_per_band).min(values.len());
        *slot = hash_band_slice(&values[start..end]);
    }
}

pub(crate) fn hash_bands(values: &[u64], num_bands: usize, rows_per_band: usize) -> Vec<u64> {
    let mut out = vec![0u64; num_bands];
    hash_bands_into(values, num_bands, rows_per_band, &mut out);
    out
}

pub(crate) enum LshBucket {
    Single(usize),
    Many(Vec<usize>),
}

impl LshBucket {
    #[inline]
    pub(crate) fn push(&mut self, id: usize) {
        match self {
            LshBucket::Single(first) => {
                *self = LshBucket::Many(vec![*first, id]);
            }
            LshBucket::Many(vec) => vec.push(id),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum CandRef {
    Existing(usize),
    Batch(usize),
}

pub(crate) fn probe_single_band(
    band_map: &hashbrown::HashMap<u64, LshBucket, IdentityBuildHasher>,
    all_bands: &[u64],
    b: usize,
    rem: usize,
    num_bands: usize,
) -> Vec<(usize, CandRef)> {
    let mut pairs: Vec<(usize, CandRef)> = Vec::new();
    let has_existing = !band_map.is_empty();
    let mut seen: hashbrown::HashMap<u64, usize, IdentityBuildHasher> =
        hashbrown::HashMap::with_capacity_and_hasher(rem.min(4096), IdentityBuildHasher::default());
    for local_i in 0..rem {
        let bh = all_bands[local_i * num_bands + b];
        if has_existing && let Some(bucket) = band_map.get(&bh) {
            match bucket {
                LshBucket::Single(id) => pairs.push((local_i, CandRef::Existing(*id))),
                LshBucket::Many(ids) => {
                    for &id in ids {
                        pairs.push((local_i, CandRef::Existing(id)));
                    }
                }
            }
        }
        match seen.entry(bh) {
            hashbrown::hash_map::Entry::Occupied(occ) => {
                // Record only the earliest batch representative to keep work O(N).
                pairs.push((local_i, CandRef::Batch(*occ.get())));
            }
            hashbrown::hash_map::Entry::Vacant(vac) => {
                vac.insert(local_i);
            }
        }
    }
    pairs
}
