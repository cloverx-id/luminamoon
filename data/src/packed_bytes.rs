use rayon::prelude::*;

pub const FNV1A_OFFSET_BASIS_U64: u64 = 0xCBF2_9CE4_8422_2325;
pub const FNV1A_PRIME_U64: u64 = 0x0000_0100_0000_01B3;

const CHUNK_BYTES: usize = 65_536;
const PAR_BYTES_THRESHOLD: usize = 131_072;
const PAR_SEQS_THRESHOLD: usize = 4_096;

pub fn ascii_lower_into(src: &[u8], dst: &mut [u8]) -> Result<(), String> {
    if src.len() != dst.len() {
        return Err(format!(
            "payload length mismatch: src={} vs dst={}",
            src.len(),
            dst.len()
        ));
    }
    if src.len() < PAR_BYTES_THRESHOLD {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s.to_ascii_lowercase();
        }
        return Ok(());
    }
    dst.par_chunks_mut(CHUNK_BYTES)
        .zip(src.par_chunks(CHUNK_BYTES))
        .for_each(|(d_chunk, s_chunk)| {
            for (d, &s) in d_chunk.iter_mut().zip(s_chunk.iter()) {
                *d = s.to_ascii_lowercase();
            }
        });
    Ok(())
}

pub fn unpack_to_dense_into(
    offsets: &[i32],
    payload: &[u8],
    dst_dense: &mut [u8],
    max_len: usize,
    pad_value: u8,
) -> Result<(), String> {
    if offsets.is_empty() {
        return Err("offsets must contain at least 1 element".to_owned());
    }
    let num_seqs = offsets.len() - 1;
    let expected = num_seqs
        .checked_mul(max_len)
        .ok_or_else(|| "dense output size overflow".to_owned())?;
    if dst_dense.len() != expected {
        return Err(format!(
            "dense buffer length mismatch: got {}, expected {}",
            dst_dense.len(),
            expected
        ));
    }
    if num_seqs == 0 || max_len == 0 {
        return Ok(());
    }
    validate_offsets(offsets, payload.len())?;

    let fill_row = |(row, dst_row): (usize, &mut [u8])| {
        let s = offsets[row] as usize;
        let e = offsets[row + 1] as usize;
        let copy_len = (e - s).min(max_len);
        dst_row[..copy_len].copy_from_slice(&payload[s..s + copy_len]);
        if copy_len < max_len {
            dst_row[copy_len..].fill(pad_value);
        }
    };

    if expected < PAR_BYTES_THRESHOLD {
        dst_dense
            .chunks_exact_mut(max_len)
            .enumerate()
            .for_each(fill_row);
    } else {
        dst_dense
            .par_chunks_exact_mut(max_len)
            .enumerate()
            .for_each(fill_row);
    }
    Ok(())
}

pub fn pack_from_dense_into(
    src_dense: &[u8],
    offsets: &[i32],
    dst_payload: &mut [u8],
    width: usize,
) -> Result<(), String> {
    if offsets.is_empty() {
        return Err("offsets must contain at least 1 element".to_owned());
    }
    let num_seqs = offsets.len() - 1;
    let expected = num_seqs
        .checked_mul(width)
        .ok_or_else(|| "dense input size overflow".to_owned())?;
    if src_dense.len() != expected {
        return Err(format!(
            "dense input length mismatch: got {}, expected {}",
            src_dense.len(),
            expected
        ));
    }
    validate_offsets(offsets, dst_payload.len())?;
    if num_seqs == 0 || dst_payload.is_empty() {
        return Ok(());
    }

    for row in 0..num_seqs {
        let len = (offsets[row + 1] - offsets[row]) as usize;
        if len > width {
            return Err(format!("sequence {row} length {len} exceeds width {width}"));
        }
    }

    if dst_payload.len() < PAR_BYTES_THRESHOLD {
        for row in 0..num_seqs {
            let s = offsets[row] as usize;
            let e = offsets[row + 1] as usize;
            let len = e - s;
            let src_start = row * width;
            dst_payload[s..e].copy_from_slice(&src_dense[src_start..src_start + len]);
        }
        return Ok(());
    }

    let mut slices: Vec<&mut [u8]> = Vec::with_capacity(num_seqs);
    let mut rem = dst_payload;
    for row in 0..num_seqs {
        let len = (offsets[row + 1] - offsets[row]) as usize;
        let (head, tail) = rem.split_at_mut(len);
        slices.push(head);
        rem = tail;
    }

    slices
        .into_par_iter()
        .enumerate()
        .for_each(|(row, dst_row)| {
            let src_start = row * width;
            dst_row.copy_from_slice(&src_dense[src_start..src_start + dst_row.len()]);
        });
    Ok(())
}

pub fn hash64_fnv1a_into(
    offsets: &[i32],
    payload: &[u8],
    dst_i64: &mut [i64],
    seed: u64,
) -> Result<(), String> {
    if offsets.is_empty() {
        return Err("offsets must contain at least 1 element".to_owned());
    }
    let num_seqs = offsets.len() - 1;
    if dst_i64.len() != num_seqs {
        return Err(format!(
            "hash output length mismatch: got {}, expected {}",
            dst_i64.len(),
            num_seqs
        ));
    }
    validate_offsets(offsets, payload.len())?;

    let basis = FNV1A_OFFSET_BASIS_U64 ^ seed;
    let hash_row = |(row, out): (usize, &mut i64)| {
        let s = offsets[row] as usize;
        let e = offsets[row + 1] as usize;
        let mut h = basis;
        for &b in &payload[s..e] {
            h = (h ^ u64::from(b)).wrapping_mul(FNV1A_PRIME_U64);
        }
        *out = h as i64;
    };

    if payload.len() < PAR_BYTES_THRESHOLD && num_seqs < PAR_SEQS_THRESHOLD {
        dst_i64.iter_mut().enumerate().for_each(hash_row);
    } else {
        dst_i64.par_iter_mut().enumerate().for_each(hash_row);
    }
    Ok(())
}

pub fn is_ascii_into(offsets: &[i32], payload: &[u8], dst_u8: &mut [u8]) -> Result<(), String> {
    if offsets.is_empty() {
        return Err("offsets must contain at least 1 element".to_owned());
    }
    let num_seqs = offsets.len() - 1;
    if dst_u8.len() != num_seqs {
        return Err(format!(
            "is_ascii output length mismatch: got {}, expected {}",
            dst_u8.len(),
            num_seqs
        ));
    }
    validate_offsets(offsets, payload.len())?;

    let check_row = |(row, out): (usize, &mut u8)| {
        let s = offsets[row] as usize;
        let e = offsets[row + 1] as usize;
        *out = u8::from(payload[s..e].is_ascii());
    };

    if payload.len() < PAR_BYTES_THRESHOLD && num_seqs < PAR_SEQS_THRESHOLD {
        dst_u8.iter_mut().enumerate().for_each(check_row);
    } else {
        dst_u8.par_iter_mut().enumerate().for_each(check_row);
    }
    Ok(())
}

pub fn byte_histogram_into(payload: &[u8], dst_i64: &mut [i64]) -> Result<(), String> {
    if dst_i64.len() != 256 {
        return Err(format!(
            "histogram output must have 256 elements, got {}",
            dst_i64.len()
        ));
    }
    if payload.len() < PAR_BYTES_THRESHOLD {
        let mut counts = [0u64; 256];
        for &b in payload {
            counts[usize::from(b)] += 1;
        }
        for (dst, &c) in dst_i64.iter_mut().zip(counts.iter()) {
            *dst = c as i64;
        }
        return Ok(());
    }

    let totals = payload
        .par_chunks(CHUNK_BYTES)
        .fold(
            || [0u64; 256],
            |mut acc, chunk| {
                for &b in chunk {
                    acc[usize::from(b)] += 1;
                }
                acc
            },
        )
        .reduce(
            || [0u64; 256],
            |mut a, b| {
                for (dst, &src) in a.iter_mut().zip(b.iter()) {
                    *dst += src;
                }
                a
            },
        );

    for (dst, &c) in dst_i64.iter_mut().zip(totals.iter()) {
        *dst = c as i64;
    }
    Ok(())
}

fn validate_offsets(offsets: &[i32], payload_len: usize) -> Result<(), String> {
    if offsets[0] != 0 {
        return Err(format!("offsets[0] must be 0, got {}", offsets[0]));
    }
    let last = *offsets.last().unwrap_or(&0);
    if last < 0 || (last as usize) != payload_len {
        return Err(format!(
            "offsets[-1] ({last}) does not match payload length ({payload_len})"
        ));
    }
    for pair in offsets.windows(2) {
        if pair[1] < pair[0] {
            return Err("offsets must be monotonically non-decreasing".to_owned());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_packed_bytes_rust_ops_parity() {
        let payload = b"Hello World!caf\xc3\xa9".to_vec();
        let offsets = vec![0i32, 12, 17];

        let mut lower = vec![0u8; payload.len()];
        ascii_lower_into(&payload, &mut lower).unwrap();
        assert_eq!(&lower[..12], b"hello world!");
        assert_eq!(&lower[12..], b"caf\xc3\xa9");

        let mut ascii = vec![0u8; 2];
        is_ascii_into(&offsets, &payload, &mut ascii).unwrap();
        assert_eq!(ascii, vec![1, 0]);

        let mut dense = vec![0u8; 2 * 12];
        unpack_to_dense_into(&offsets, &payload, &mut dense, 12, b'_').unwrap();
        assert_eq!(&dense[..12], b"Hello World!");
        assert_eq!(&dense[12..17], b"caf\xc3\xa9");
        assert_eq!(&dense[17..24], b"_______");

        let mut repacked = vec![0u8; payload.len()];
        pack_from_dense_into(&dense, &offsets, &mut repacked, 12).unwrap();
        assert_eq!(repacked, payload);

        let mut hashes = vec![0i64; 2];
        hash64_fnv1a_into(&offsets, &payload, &mut hashes, 0).unwrap();
        assert_ne!(hashes[0], hashes[1]);

        let mut hist = vec![0i64; 256];
        byte_histogram_into(&payload, &mut hist).unwrap();
        assert_eq!(hist.iter().sum::<i64>() as usize, payload.len());
    }
}
