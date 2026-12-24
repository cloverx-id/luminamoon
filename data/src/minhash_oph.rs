use xxhash_rust::xxh3::xxh3_64;

const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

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
pub(crate) fn hash_shingle_slice(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    if len <= 8 {
        let mut buf = [0u8; 8];
        buf[..len].copy_from_slice(bytes);
        let word = u64::from_le_bytes(buf);
        mix64(word ^ (len as u64).wrapping_mul(GOLDEN_GAMMA))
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
            for i in 0..fast_end {
                let word = u64::from_le_bytes([
                    raw[i],
                    raw[i + 1],
                    raw[i + 2],
                    raw[i + 3],
                    raw[i + 4],
                    raw[i + 5],
                    raw[i + 6],
                    raw[i + 7],
                ]) & mask;
                on_hash(mix64(word ^ len_seed));
            }
            for i in fast_end..total {
                let mut buf = [0u8; 8];
                buf[..ek].copy_from_slice(&raw[i..i + ek]);
                on_hash(mix64(u64::from_le_bytes(buf) ^ len_seed));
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

pub(crate) fn hash_bands(values: &[u64], num_bands: usize, rows_per_band: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(num_bands);
    let mut stack_buf = [0u8; 512];
    for b in 0..num_bands {
        let start = b * rows_per_band;
        let end = (start + rows_per_band).min(values.len());
        let slice = &values[start..end];
        let byte_len = slice.len() * 8;
        if byte_len <= stack_buf.len() {
            for (j, &v) in slice.iter().enumerate() {
                stack_buf[j * 8..(j + 1) * 8].copy_from_slice(&v.to_le_bytes());
            }
            out.push(xxh3_64(&stack_buf[..byte_len]));
        } else {
            let mut heap_buf = Vec::with_capacity(byte_len);
            for &v in slice {
                heap_buf.extend_from_slice(&v.to_le_bytes());
            }
            out.push(xxh3_64(&heap_buf));
        }
    }
    out
}
