//! Unit, integrity, and release-throughput tests for LMST `.st` / `.stringtensor` containers.

use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};

use crate::lmst_codec::{LmstCodec, LmstModality};
use crate::lmst_format::LmstWriter;
use crate::lmst_reader::{LmstReader, is_lmst_file};
use crate::string_tensor::StringTensor;

fn temp_file(name: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("luminamoon_lmst_{}_{name}", std::process::id()));
    p
}

#[test]
fn test_lmst_text_all_codecs_and_renamed_extension_magic_sniff() {
    for codec in [LmstCodec::None, LmstCodec::Lz4, LmstCodec::Zstd] {
        let path = temp_file(&format!("text_{}.st", codec.as_str()));
        let mut w = LmstWriter::create(
            &path,
            LmstModality::Text,
            codec,
            Some(r#"{"dataset":"demo"}"#),
        )
        .unwrap();
        w.write_text_slice(&["hello world", "luminamoon string tensor 2026 🚀"])
            .unwrap();
        w.write_text_slice(&["third row", "fourth row", "fifth row"])
            .unwrap();
        assert_eq!(w.finish().unwrap(), 5);

        // Rename .st -> .arbitrary_ext and verify header magic sniff still works!
        let renamed = temp_file(&format!("text_{}.custom_ext", codec.as_str()));
        let _ = fs::remove_file(&renamed);
        fs::rename(&path, &renamed).unwrap();
        assert!(is_lmst_file(&renamed));

        let r = LmstReader::open(&renamed).unwrap();
        assert_eq!(r.total_rows(), 5);
        assert_eq!(r.num_blocks(), 2);
        assert_eq!(r.metadata(), Some(r#"{"dataset":"demo"}"#));

        // Cross-block O(1) random-access slice
        let slice = r.read_text_slice(1, 3).unwrap();
        assert_eq!(
            slice.to_vec(),
            vec![
                "luminamoon string tensor 2026 🚀",
                "third row",
                "fourth row"
            ]
        );
        let _ = fs::remove_file(&renamed);
    }
}

#[test]
fn test_lmst_image_auto_skips_compression_and_multimodal_roundtrip() {
    let img_path = temp_file("images.stringtensor");
    let fake_jpeg = [0xFFu8, 0xD8, 0xFF, 0xE0, 1, 2, 3, 4, 5, 6];
    let fake_png = [0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 9, 8];

    let mut w = LmstWriter::create(&img_path, LmstModality::Image, LmstCodec::Lz4, None).unwrap();
    w.write_image_block(&[&fake_jpeg, &fake_png]).unwrap();
    assert_eq!(w.finish().unwrap(), 2);

    let r = LmstReader::open(&img_path).unwrap();
    assert_eq!(r.block_info(0).unwrap().codec, LmstCodec::None);
    let imgs = r.read_image_block(0).unwrap();
    assert_eq!(imgs[0], fake_jpeg);
    assert_eq!(imgs[1], fake_png);
    let _ = fs::remove_file(&img_path);

    // Multimodal block: text + image + pre-tokenized IDs in one container
    let mm_path = temp_file("mm.st");
    let mut mw =
        LmstWriter::create(&mm_path, LmstModality::Multimodal, LmstCodec::Zstd, None).unwrap();
    let st = StringTensor::try_from_str_slice(&["caption one", "caption two"]).unwrap();
    mw.write_multimodal_block(
        &st,
        &[&fake_jpeg, &fake_png],
        &[10, 20, 30, 40, 50],
        &[0, 2, 5],
    )
    .unwrap();
    assert_eq!(mw.finish().unwrap(), 2);

    let mr = LmstReader::open(&mm_path).unwrap();
    let mm = mr.read_multimodal_block(0).unwrap();
    assert_eq!(mm.texts.to_vec(), vec!["caption one", "caption two"]);
    assert_eq!(mm.images[0], fake_jpeg);
    assert_eq!(mm.token_ids, vec![10, 20, 30, 40, 50]);
    assert_eq!(mm.token_offsets, vec![0, 2, 5]);
    let _ = fs::remove_file(&mm_path);
}

#[test]
fn test_lmst_crc32_corruption_detection() {
    let path = temp_file("corrupt.st");
    let mut w = LmstWriter::create(&path, LmstModality::Text, LmstCodec::Lz4, None).unwrap();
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

    let r = LmstReader::open(&path).unwrap();
    assert!(
        r.read_text_block(0).is_err(),
        "corrupted block must fail CRC32"
    );
    let _ = fs::remove_file(&path);
}
