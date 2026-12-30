//! Unit, integrity, and release-throughput tests for Lune `.lune` containers.

use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};

use crate::lune_codec::{LuneCodec, LuneModality};
use crate::lune_format::{LUNE_BLOCK_FLAG_TOKENS_U16, LuneTokenDtype, LuneWriter};
use crate::lune_reader::{LuneReader, is_lune_file};
use crate::string_tensor::StringTensor;

fn temp_file(name: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("luminamoon_lune_{}_{name}", std::process::id()));
    p
}

#[test]
fn test_lune_text_all_codecs_and_renamed_extension_magic_sniff() {
    for codec in [LuneCodec::None, LuneCodec::Lz4, LuneCodec::Zstd] {
        let path = temp_file(&format!("text_{}.lune", codec.as_str()));
        let mut w = LuneWriter::create(
            &path,
            LuneModality::Text,
            codec,
            Some(r#"{"dataset":"demo"}"#),
        )
        .unwrap();
        w.write_text_slice(&["hello world", "luminamoon string tensor 2026"])
            .unwrap();
        w.write_text_slice(&["third row", "fourth row", "fifth row"])
            .unwrap();
        assert_eq!(w.finish().unwrap(), 5);

        // Rename .lune -> .arbitrary_ext and verify header magic sniff still works.
        let renamed = temp_file(&format!("text_{}.custom_ext", codec.as_str()));
        let _ = fs::remove_file(&renamed);
        fs::rename(&path, &renamed).unwrap();
        assert!(is_lune_file(&renamed));

        let r = LuneReader::open(&renamed).unwrap();
        assert_eq!(r.total_rows(), 5);
        assert_eq!(r.num_blocks(), 2);
        assert_eq!(r.metadata(), Some(r#"{"dataset":"demo"}"#));

        // Cross-block O(log B) random-access slice
        let slice = r.read_text_slice(1, 3).unwrap();
        assert_eq!(
            slice.to_vec(),
            vec!["luminamoon string tensor 2026", "third row", "fourth row"]
        );
        let _ = fs::remove_file(&renamed);
    }
}

#[test]
fn test_lune_image_auto_skips_compression_and_multimodal_roundtrip() {
    let img_path = temp_file("images.lune");
    let fake_jpeg = [0xFFu8, 0xD8, 0xFF, 0xE0, 1, 2, 3, 4, 5, 6];
    let fake_png = [0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 9, 8];

    let mut w = LuneWriter::create(&img_path, LuneModality::Image, LuneCodec::Lz4, None).unwrap();
    w.write_image_block(&[&fake_jpeg, &fake_png]).unwrap();
    assert_eq!(w.finish().unwrap(), 2);

    let r = LuneReader::open(&img_path).unwrap();
    assert_eq!(r.block_info(0).unwrap().codec, LuneCodec::None);
    let imgs = r.read_image_block(0).unwrap();
    assert_eq!(imgs[0], fake_jpeg);
    assert_eq!(imgs[1], fake_png);
    let _ = fs::remove_file(&img_path);

    // Multimodal block: text + image + pre-tokenized uint16 IDs in one container
    let mm_path = temp_file("mm.lune");
    let mut mw =
        LuneWriter::create(&mm_path, LuneModality::Multimodal, LuneCodec::Zstd, None).unwrap();
    let st = StringTensor::try_from_str_slice(&["caption one", "caption two"]).unwrap();
    mw.write_multimodal_block_u16(
        &st,
        &[&fake_jpeg, &fake_png],
        &[10u16, 20, 30, 40, 65_535],
        &[0, 2, 5],
    )
    .unwrap();
    assert_eq!(mw.finish().unwrap(), 2);

    let mr = LuneReader::open(&mm_path).unwrap();
    let mm = mr.read_multimodal_block(0).unwrap();
    assert_eq!(mm.texts.to_vec(), vec!["caption one", "caption two"]);
    assert_eq!(mm.images[0], fake_jpeg);
    assert_eq!(mm.token_ids, vec![10, 20, 30, 40, 65_535]);
    assert_eq!(mm.token_offsets, vec![0, 2, 5]);
    assert_eq!(mm.token_dtype, LuneTokenDtype::U16);
    let _ = fs::remove_file(&mm_path);
}

#[test]
fn test_lune_token_blocks_u16_and_u32_roundtrip_and_validation() {
    let path = temp_file("tokens.lune");
    let mut w = LuneWriter::create(&path, LuneModality::Tokens, LuneCodec::Lz4, None).unwrap();
    w.write_token_block_u16(&[0u16, 1, 255, 65_535], &[0, 2, 4])
        .unwrap();

    let u16_ids_bytes: Vec<u8> = [42u16, 1024, 65_534]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let off_bytes: Vec<u8> = [0u32, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
    w.write_token_block_u16_bytes(&u16_ids_bytes, &off_bytes)
        .unwrap();

    w.write_token_block(&[70_000u32, 128_000], &[0, 2]).unwrap();
    w.write_token_block_u16(&[], &[0]).unwrap();

    // Reject odd byte count or non-monotonic offsets
    assert!(
        w.write_token_block_u16_bytes(&[1u8, 2, 3], &off_bytes)
            .is_err()
    );
    assert!(w.write_token_block_u16(&[1u16, 2], &[0, 2, 1]).is_err());
    assert!(w.write_token_block_u16(&[1u16, 2], &[0, 5]).is_err());

    assert_eq!(w.finish().unwrap(), 4);

    let r = LuneReader::open(&path).unwrap();
    assert_eq!(r.num_blocks(), 4);
    assert_eq!(
        r.block_info(0).unwrap().flags & LUNE_BLOCK_FLAG_TOKENS_U16,
        LUNE_BLOCK_FLAG_TOKENS_U16
    );
    assert_eq!(r.block_info(2).unwrap().flags, 0);

    let (ids0_u16, off0) = r.read_token_block_u16(0).unwrap();
    assert_eq!(ids0_u16, vec![0u16, 1, 255, 65_535]);
    assert_eq!(off0, vec![0, 2, 4]);
    let (ids0_u32, _) = r.read_token_block(0).unwrap();
    assert_eq!(ids0_u32, vec![0u32, 1, 255, 65_535]);

    let (buf1, off1, dt1) = r.read_token_block_buffers(1).unwrap();
    assert_eq!(dt1, LuneTokenDtype::U16);
    assert_eq!(buf1, u16_ids_bytes);
    assert_eq!(off1, off_bytes);

    let (ids2_u32, off2) = r.read_token_block(2).unwrap();
    assert_eq!(ids2_u32, vec![70_000u32, 128_000]);
    assert_eq!(off2, vec![0, 2]);
    assert!(r.read_token_block_u16(2).is_err());

    let (buf3, _, dt3) = r.read_token_block_buffers(3).unwrap();
    assert!(buf3.is_empty());
    assert_eq!(dt3, LuneTokenDtype::U16);
    let _ = fs::remove_file(&path);
}

#[test]
fn test_lune_crc32_corruption_detection() {
    let path = temp_file("corrupt.lune");
    let mut w = LuneWriter::create(&path, LuneModality::Text, LuneCodec::Lz4, None).unwrap();
    w.write_text_slice(&["integrity check row one", "integrity check row two"])
        .unwrap();
    w.finish().unwrap();

    // Flip 1 byte inside block 0 payload
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    f.seek(SeekFrom::Start(70)).unwrap();
    f.write_all(&[0xAA]).unwrap();
    drop(f);

    let r = LuneReader::open(&path).unwrap();
    assert!(
        r.read_text_block(0).is_err(),
        "corrupted block must fail CRC32"
    );
    let _ = fs::remove_file(&path);
}

#[test]
#[ignore]
fn bench_lune_parallel_release() {
    use std::time::Instant;
    let threads = rayon::current_num_threads();
    let block_rows: Vec<String> = (0..4096)
        .map(|i| {
            format!(
                "row={i:06} | The quick brown fox jumps over the lazy dog while LuminaMoon streams StringTensor blocks in 2026! "
            )
        })
        .collect();
    let st_block = StringTensor::try_from_str_slice(&block_rows).unwrap();
    let raw_block_bytes: usize = block_rows.iter().map(String::len).sum();
    let n_blocks = 128usize;
    let total_raw_mb = (raw_block_bytes * n_blocks) as f64 / 1e6;
    let block_refs: Vec<&StringTensor> = (0..n_blocks).map(|_| &st_block).collect();
    let all_idxs: Vec<usize> = (0..n_blocks).collect();
    println!(
        "Shard workload: {n_blocks} blocks x 4096 rows = {total_raw_mb:.1} MB raw UTF-8 ({threads}T Rayon)"
    );

    for codec in [LuneCodec::None, LuneCodec::Lz4, LuneCodec::Zstd] {
        let path = temp_file(&format!("bench_par_{}.lune", codec.as_str()));
        let _ = fs::remove_file(&path);

        let t_w = Instant::now();
        let mut w = LuneWriter::create(&path, LuneModality::Text, codec, None).unwrap();
        w.write_text_blocks_parallel(&block_refs).unwrap();
        w.finish().unwrap();
        let w_ms = t_w.elapsed().as_secs_f64() * 1000.0;
        let file_mb = fs::metadata(&path).unwrap().len() as f64 / 1e6;

        let r = LuneReader::open(&path).unwrap();
        let t_st = Instant::now();
        let sts = r.read_text_blocks_parallel(&all_idxs).unwrap();
        let st_ms = t_st.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(sts.len(), n_blocks);

        let t_buf = Instant::now();
        let bufs = r.read_text_buffers_parallel(&all_idxs).unwrap();
        let buf_ms = t_buf.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(bufs.len(), n_blocks);

        println!(
            "  codec={:<4} | file={:>5.2} MB | MT_write={:>6.2} ms ({:>7.1} MB/s) | MT_StringTensor={:>5.2} ms ({:>7.1} MB/s) | MT_GPUBuf={:>5.2} ms ({:>7.1} MB/s)",
            codec.as_str(),
            file_mb,
            w_ms,
            total_raw_mb / (w_ms / 1000.0),
            st_ms,
            total_raw_mb / (st_ms / 1000.0),
            buf_ms,
            total_raw_mb / (buf_ms / 1000.0),
        );
        let _ = fs::remove_file(&path);
    }
}

#[test]
fn lune_raw_rgb_image_block_roundtrip() {
    let path = temp_file("raw_rgb_roundtrip.lune");
    let _ = fs::remove_file(&path);

    let img0 = vec![10u8, 20, 30, 40, 50, 60]; // 2x1 RGB
    let img1 = vec![255u8; 3 * 2 * 3]; // 3x2 RGB
    {
        let mut w =
            LuneWriter::create(&path, LuneModality::RawRgbImage, LuneCodec::None, None).unwrap();
        w.write_raw_rgb_block(&[2, 3], &[1, 2], &[7, 42], &[&img0, &img1])
            .unwrap();
        // Reject mismatched pixel length
        assert!(w.write_raw_rgb_block(&[2], &[2], &[0], &[&img0]).is_err());
        w.finish().unwrap();
    }

    let r = LuneReader::open(&path).unwrap();
    assert_eq!(r.header().modality, LuneModality::RawRgbImage);
    assert_eq!(r.num_blocks(), 1);
    assert_eq!(r.total_rows(), 2);

    let blk = r.read_raw_rgb_block(0).unwrap();
    assert_eq!(blk.entries.len(), 2);
    assert_eq!(blk.entries[0].width, 2);
    assert_eq!(blk.entries[0].height, 1);
    assert_eq!(blk.entries[0].label, 7);
    assert_eq!(blk.entries[0].offset, 0);
    assert_eq!(blk.entries[1].width, 3);
    assert_eq!(blk.entries[1].height, 2);
    assert_eq!(blk.entries[1].label, 42);
    assert_eq!(blk.entries[1].offset, 6);
    assert_eq!(&blk.payload[0..6], img0.as_slice());
    assert_eq!(&blk.payload[6..24], img1.as_slice());

    let _ = fs::remove_file(&path);
}

#[test]
fn lune_security_bounds_and_drop_cleanup() {
    use crate::lune_wire::unpack_bytes_stream;

    // 1. Non-monotonic offsets [10, 5, 0] must return Err, never panic.
    let mut bad = Vec::new();
    bad.extend_from_slice(&3u32.to_le_bytes());
    for off in [10u32, 5, 0] {
        bad.extend_from_slice(&off.to_le_bytes());
    }
    bad.extend_from_slice(&[0u8; 12]);
    assert!(unpack_bytes_stream(&bad).is_err());

    // 2. read_text_slice(1, usize::MAX) must saturate cleanly without overflow panic.
    let path = temp_file("bounds_slice.lune");
    let _ = fs::remove_file(&path);
    {
        let mut w = LuneWriter::create(&path, LuneModality::Text, LuneCodec::None, None).unwrap();
        w.write_text_slice(&["alpha", "beta"]).unwrap();
        w.finish().unwrap();
    }
    let r = LuneReader::open(&path).unwrap();
    let sliced = r.read_text_slice(1, usize::MAX).unwrap();
    assert_eq!(sliced.to_vec(), vec!["beta"]);

    // 3. Dropping an unfinished writer removes its staged temp file.
    let tmp_check = temp_file("dropped_writer.lune");
    let parent = tmp_check.parent().unwrap().to_path_buf();
    {
        let _w = LuneWriter::create(&tmp_check, LuneModality::Text, LuneCodec::None, None).unwrap();
    }
    assert!(!tmp_check.exists());
    let leftover = fs::read_dir(&parent)
        .unwrap()
        .filter_map(|e| e.ok())
        .any(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("dropped_writer.lune.tmp.")
        });
    assert!(!leftover, "staged temp file must be cleaned up on Drop");

    let _ = fs::remove_file(&path);
}
