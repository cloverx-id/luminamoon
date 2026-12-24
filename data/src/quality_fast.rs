use hashbrown::HashSet;
use xxhash_rust::xxh3::xxh3_64;

const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

#[inline(always)]
fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

#[inline(always)]
fn mix64(mut z: u64) -> u64 {
    z ^= z >> 33;
    z = z.wrapping_mul(0xff51_afd7_ed55_8ccd);
    z ^= z >> 33;
    z = z.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    z ^= z >> 33;
    z
}

#[inline(always)]
fn hash_word_fast(word: &[u8]) -> u64 {
    let len = word.len();
    if len <= 8 {
        let mut buf = [0u8; 8];
        buf[..len].copy_from_slice(word);
        mix64(u64::from_le_bytes(buf) ^ (len as u64).wrapping_mul(GOLDEN_GAMMA))
    } else {
        xxh3_64(word)
    }
}

/// Computes `(word_count, shannon_entropy, symbol_ratio)` in a single pass over ASCII bytes.
/// Derives visible/symbol totals from the 128-bin frequency table to keep the hot byte loop minimal.
pub(crate) fn ascii_char_word_stats(bytes: &[u8], need_entropy: bool) -> (usize, f64, f64) {
    if bytes.is_empty() {
        return (0, 0.0, 0.0);
    }
    let mut freq = [0u64; 128];
    let mut words = 0usize;
    let mut prev_ws = true;
    for &b in bytes {
        freq[(b & 0x7f) as usize] += 1;
        let ws = is_ascii_ws(b);
        words += usize::from(!ws && prev_ws);
        prev_ws = ws;
    }

    let mut visible = 0u64;
    let mut symbols = 0u64;
    let mut sum_c_log_c = 0.0f64;
    for (idx, &c) in freq.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let b = idx as u8;
        if !is_ascii_ws(b) {
            visible += c;
            if !b.is_ascii_alphanumeric() {
                symbols += c;
            }
        }
        if need_entropy {
            let cf = c as f64;
            sum_c_log_c += cf * cf.log2();
        }
    }

    let entropy = if need_entropy {
        let n = bytes.len() as f64;
        (n.log2() - sum_c_log_c / n).max(0.0)
    } else {
        0.0
    };
    let symbol_ratio = if visible == 0 {
        0.0
    } else {
        (symbols as f64) / (visible as f64)
    };
    (words, entropy, symbol_ratio)
}

/// Computes word-trigram repetition ratio in a single streaming pass over ASCII bytes
/// without allocating a `Vec<&str>` or heap `HashSet` for documents with `<= 256` unique trigrams.
pub(crate) fn streaming_repetition_ratio_ascii(bytes: &[u8]) -> f64 {
    const STACK_CAP: usize = 512;
    const STACK_MASK: usize = STACK_CAP - 1;
    const STACK_LIMIT: usize = 256;

    let mut stack_table = [0u64; STACK_CAP];
    let mut heap_set: Option<HashSet<u64>> = None;
    let mut unique = 0usize;
    let mut word_count = 0usize;
    let mut h0 = 0u64;
    let mut h1 = 0u64;

    let mut i = 0usize;
    let len = bytes.len();
    while i < len {
        while i < len && is_ascii_ws(bytes[i]) {
            i += 1;
        }
        let start = i;
        while i < len && !is_ascii_ws(bytes[i]) {
            i += 1;
        }
        if start == i {
            break;
        }
        let h2 = hash_word_fast(&bytes[start..i]);
        word_count += 1;
        if word_count >= 3 {
            // Non-zero sentinel (bit 0 forced to 1) reserves 0 for empty open-addressing slots.
            let tri = mix64(h0 ^ h1.rotate_left(21) ^ h2.rotate_left(42)) | 1;
            if let Some(set) = heap_set.as_mut() {
                if set.insert(tri) {
                    unique += 1;
                }
            } else {
                let mut slot = (tri as usize) & STACK_MASK;
                loop {
                    let cur = stack_table[slot];
                    if cur == tri {
                        break;
                    }
                    if cur == 0 {
                        stack_table[slot] = tri;
                        unique += 1;
                        if unique > STACK_LIMIT {
                            let mut set = HashSet::with_capacity(STACK_CAP * 2);
                            for &v in &stack_table {
                                if v != 0 {
                                    set.insert(v);
                                }
                            }
                            heap_set = Some(set);
                        }
                        break;
                    }
                    slot = (slot + 1) & STACK_MASK;
                }
            }
        }
        h0 = h1;
        h1 = h2;
    }

    if word_count < 4 {
        return 0.0;
    }
    let total_trigrams = word_count - 2;
    1.0 - ((unique as f64) / (total_trigrams as f64))
}
