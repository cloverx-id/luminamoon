//! Experimental F2-linear homomorphic hash partitioning using hardware POPCNT.

/// Full-rank F2-linear hash partitioner satisfying `hash(x ^ y) == hash(x) ^ hash(y)`.
#[derive(Debug, Clone)]
pub struct F2LinearHasher {
    rows: Vec<u64>,
}

impl F2LinearHasher {
    /// Construct a full-rank partitioner for `num_shards` (power of two in `[2, 65536]`).
    pub fn from_seed(num_shards: usize, seed: u64) -> Result<Self, &'static str> {
        if !(2..=65536).contains(&num_shards) || !num_shards.is_power_of_two() {
            return Err("num_shards must be a power of two in [2, 65536]");
        }
        let num_bits = num_shards.trailing_zeros() as usize;
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        for _ in 0..1024 {
            let mut rows = Vec::with_capacity(num_bits);
            for _ in 0..num_bits {
                rows.push(splitmix64(&mut state));
            }
            if gf2_rank(&rows) == num_bits {
                return Ok(Self { rows });
            }
        }
        Err("failed to generate full-rank F2 matrix")
    }

    #[inline]
    pub fn partition_one(&self, key: u64) -> usize {
        let mut shard = 0usize;
        for (bit_idx, &row) in self.rows.iter().enumerate() {
            let parity = (key & row).count_ones() & 1;
            shard |= (parity as usize) << bit_idx;
        }
        shard
    }

    pub fn num_shards(&self) -> usize {
        1usize << self.rows.len()
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn gf2_rank(rows: &[u64]) -> usize {
    let mut basis: Vec<u64> = Vec::with_capacity(rows.len());
    for &row in rows {
        let mut v = row;
        for &b in &basis {
            v = v.min(v ^ b);
        }
        if v != 0 {
            basis.push(v);
            basis.sort_unstable_by(|a, b| b.cmp(a));
        }
    }
    basis.len()
}

const BF16_MAGIC: [u8; 4] = *b"LMZ1";
const BF16_VERSION: u8 = 1;
const BF16_CODEC_RLE: u8 = 0;
const BF16_HEADER_LEN: usize = 16; // magic(4) + version(1) + ndim(1) + codec(1) + reserved(1) + numel(8)

/// Bit-exact lossless BF16 (`u16` bit-pattern) encoder in shared `LMZ1` format (codec=0 RLE).
///
/// Separates each 16-bit BF16 element into an 8-bit exponent byte (RLE-packed) and a raw
/// 8-bit `(sign << 7) | mantissa` byte, preserving all 65,536 bit patterns identically and
/// interoperating directly with `luminamoon.experimental.data.decompress_bf16_lossless`.
pub fn compress_bf16_bits(bits: &[u16]) -> Vec<u8> {
    let mut rle_exp: Vec<u8> = Vec::with_capacity(bits.len() / 2 + 16);
    let mut i = 0usize;
    while i < bits.len() {
        let exp = ((bits[i] >> 7) & 0xFF) as u8;
        let mut run = 1u8;
        while i + (run as usize) < bits.len()
            && run < 255
            && (((bits[i + (run as usize)] >> 7) & 0xFF) as u8) == exp
        {
            run += 1;
        }
        rle_exp.push(run);
        rle_exp.push(exp);
        i += run as usize;
    }

    let numel_u64 = bits.len() as u64;
    let rle_len_u64 = rle_exp.len() as u64;
    let mut out = Vec::with_capacity(BF16_HEADER_LEN + 16 + rle_exp.len() + bits.len());
    out.extend_from_slice(&BF16_MAGIC);
    out.push(BF16_VERSION);
    out.push(1u8); // ndim = 1
    out.push(BF16_CODEC_RLE);
    out.push(0u8); // reserved
    out.extend_from_slice(&numel_u64.to_le_bytes());
    out.extend_from_slice(&numel_u64.to_le_bytes()); // shape[0] = numel
    out.extend_from_slice(&rle_len_u64.to_le_bytes());
    out.extend_from_slice(&rle_exp);
    for &b in bits {
        let sm = (((b >> 8) & 0x80) | (b & 0x7F)) as u8;
        out.push(sm);
    }
    out
}

/// Security-bounded lossless `LMZ1` (codec=0 RLE) BF16 decoder verifying header and
/// `max_output_bytes` before allocation.
pub fn decompress_bf16_bits(
    payload: &[u8],
    max_output_bytes: usize,
) -> Result<Vec<u16>, &'static str> {
    if payload.len() < BF16_HEADER_LEN || payload[0..4] != BF16_MAGIC {
        return Err("invalid or truncated LMZ1 header");
    }
    let version = payload[4];
    let ndim = payload[5] as usize;
    let codec = payload[6];
    if version != BF16_VERSION {
        return Err("unsupported LMZ1 version");
    }
    if ndim > 16 {
        return Err("invalid LMZ1 tensor rank");
    }
    if codec != BF16_CODEC_RLE {
        return Err("Rust decoder supports LMZ1 codec=0 (RLE) only");
    }
    let numel_u64 = u64::from_le_bytes(payload[8..16].try_into().map_err(|_| "bad numel")?);

    let numel = usize::try_from(numel_u64).map_err(|_| "numel overflow")?;
    let out_bytes = numel.checked_mul(2).ok_or("output byte size overflow")?;
    if out_bytes > max_output_bytes {
        return Err("declared output exceeds max_output_bytes limit");
    }

    let shape_bytes_len = ndim.checked_mul(8).ok_or("shape size overflow")?;
    let meta_end = BF16_HEADER_LEN
        .checked_add(shape_bytes_len)
        .and_then(|v| v.checked_add(8))
        .ok_or("header metadata overflow")?;
    if payload.len() < meta_end {
        return Err("truncated LMZ1 shape or exponent length field");
    }

    let mut prod = 1u64;
    for d_idx in 0..ndim {
        let off = BF16_HEADER_LEN + d_idx * 8;
        let dim = u64::from_le_bytes(payload[off..off + 8].try_into().map_err(|_| "bad dim")?);
        prod = prod.checked_mul(dim).ok_or("shape product overflow")?;
    }
    if prod != numel_u64 {
        return Err("shape product does not match declared numel");
    }

    let rle_len_u64 = u64::from_le_bytes(
        payload[BF16_HEADER_LEN + shape_bytes_len..meta_end]
            .try_into()
            .map_err(|_| "bad rle_len")?,
    );
    let rle_len = usize::try_from(rle_len_u64).map_err(|_| "rle_len overflow")?;
    if !rle_len.is_multiple_of(2) {
        return Err("odd RLE exponent stream length");
    }
    let expected_len = meta_end
        .checked_add(rle_len)
        .and_then(|v| v.checked_add(numel))
        .ok_or("payload length overflow")?;
    if payload.len() != expected_len {
        return Err("payload length mismatch");
    }

    let rle_slice = &payload[meta_end..meta_end + rle_len];
    let sm_slice = &payload[meta_end + rle_len..];
    let mut out = Vec::with_capacity(numel);

    let mut idx = 0usize;
    let (pairs, _) = rle_slice.as_chunks::<2>();
    for pair in pairs {
        let run = pair[0] as usize;
        let exp = pair[1] as u16;
        if run == 0 || idx.checked_add(run).is_none_or(|end| end > numel) {
            return Err("RLE run out of bounds");
        }
        for k in 0..run {
            let sm = sm_slice[idx + k] as u16;
            let val = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F);
            out.push(val);
        }
        idx += run;
    }
    if idx != numel {
        return Err("decoded exponent count does not match numel");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f2_hash_is_exact_xor_homomorphism_and_balanced_under_constant_prefix() {
        let hasher = F2LinearHasher::from_seed(16, 42).unwrap();
        for i in 0u64..256 {
            let x = i.wrapping_mul(0x1234_5678_9ABC_DEF1);
            let y = (i + 7).wrapping_mul(0x0FED_CBA9_8765_4321);
            assert_eq!(
                hasher.partition_one(x ^ y),
                hasher.partition_one(x) ^ hasher.partition_one(y)
            );
        }

        // 48-bit constant prefix stress test (must stay balanced across all 16 shards).
        let prefix = 0xDEAD_BEEF_CAFE_0000u64;
        let mut counts = [0usize; 16];
        for low in 0u64..16_384 {
            counts[hasher.partition_one(prefix | low)] += 1;
        }
        for &c in &counts {
            assert!(c > 900 && c < 1150, "unbalanced shard count: {c}");
        }
    }

    #[test]
    fn bf16_lossless_codec_preserves_all_65536_bit_patterns_and_blocks_zip_bombs() {
        let all_bits: Vec<u16> = (0u16..=u16::MAX).collect();
        let encoded = compress_bf16_bits(&all_bits);
        let decoded = decompress_bf16_bits(&encoded, 256 * 1024).unwrap();
        assert_eq!(decoded, all_bits);

        // Realistic narrow-exponent weights must shrink significantly.
        let weights: Vec<u16> = (0..4096u16).map(|i| 0x3F00u16 | (i & 0x7F)).collect();
        let enc_w = compress_bf16_bits(&weights);
        assert!(enc_w.len() < weights.len() * 2 * 60 / 100);
        assert_eq!(decompress_bf16_bits(&enc_w, 64 * 1024).unwrap(), weights);

        // Oversized header declaration must fail before allocating.
        let mut bomb = enc_w.clone();
        bomb[8..16].copy_from_slice(&(100_000_000u64).to_le_bytes());
        assert!(decompress_bf16_bits(&bomb, 64 * 1024).is_err());
    }
}
