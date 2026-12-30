//! Unit, security, and release-scaling tests for SentencePiece / Unigram LM tokenizer.

use crate::string_tensor::StringTensor;
use crate::unigram_proto::{PieceType, UnigramConfig, UnigramPiece, parse_spm_model_bytes};
use crate::unigram_tokenizer::UnigramTokenizer;
use crate::unigram_train::digamma;

fn sample_vocab_with_bytes() -> Vec<UnigramPiece> {
    let mut pieces = vec![
        UnigramPiece {
            piece: "<unk>".into(),
            score: 0.0,
            kind: PieceType::Unknown,
        },
        UnigramPiece {
            piece: "<s>".into(),
            score: 0.0,
            kind: PieceType::Control,
        },
        UnigramPiece {
            piece: "</s>".into(),
            score: 0.0,
            kind: PieceType::Control,
        },
    ];
    for b in 0u8..=255 {
        pieces.push(UnigramPiece {
            piece: format!("<0x{b:02X}>"),
            score: 0.0,
            kind: PieceType::Byte,
        });
    }
    let normal = [
        ("\u{2581}", -2.5),
        ("\u{2581}the", -0.8),
        ("\u{2581}th", -2.1),
        ("t", -3.5),
        ("h", -3.6),
        ("e", -2.9),
        ("he", -1.9),
        ("re", -2.0),
        ("ere", -1.7),
        ("r", -3.2),
        ("a", -3.0),
        ("b", -3.1),
        ("ab", -1.5),
        ("ba", -1.6),
        ("aba", -1.1),
        ("0", -2.0),
        ("1", -2.0),
        ("2", -2.0),
        ("3", -2.0),
    ];
    for (p, sc) in normal {
        pieces.push(UnigramPiece {
            piece: p.into(),
            score: sc,
            kind: PieceType::Normal,
        });
    }
    pieces
}

#[test]
fn test_unigram_viterbi_byte_fallback_emoji_and_split_digits() {
    let tok =
        UnigramTokenizer::from_parts(sample_vocab_with_bytes(), UnigramConfig::default()).unwrap();

    // Optimal Viterbi on "there": "▁the" (-0.8) + "re" (-2.0) = -2.8 > "▁th" (-2.1) + "ere" (-1.7) = -3.8
    let ids = tok.encode("there");
    let toks: Vec<&str> = ids.iter().map(|&i| tok.id_to_token(i).unwrap()).collect();
    assert_eq!(toks, vec!["\u{2581}the", "re"]);
    assert_eq!(tok.decode(&ids, true), "there");

    // Lossless UTF-8 byte_fallback on 4-byte emoji + CJK (not in normal vocab!)
    let mixed = "there 🚀 日本語 2026!";
    let ids_m = tok.encode(mixed);
    assert_eq!(tok.decode(&ids_m, true), mixed);

    // split_digits isolates digits individually
    let ids_d = tok.encode("123");
    let d_toks: Vec<&str> = ids_d.iter().map(|&i| tok.id_to_token(i).unwrap()).collect();
    assert!(d_toks.contains(&"1") && d_toks.contains(&"2") && d_toks.contains(&"3"));
    assert_eq!(tok.decode(&ids_d, true), "123");
}

#[test]
fn test_unigram_ffbs_subword_regularization_and_guards() {
    let tok =
        UnigramTokenizer::from_parts(sample_vocab_with_bytes(), UnigramConfig::default()).unwrap();

    // Invalid alpha rejected cleanly
    assert!(tok.sample_encode("ababa", -0.1, 0).is_err());
    assert!(tok.sample_encode("ababa", f64::NAN, 0).is_err());

    // Low temperature / alpha=0.5 produces multiple valid decodable segmentations
    let mut distinct = std::collections::HashSet::new();
    for seed in 0..64u64 {
        let ids = tok.sample_encode("ababa", 0.5, seed).unwrap();
        assert_eq!(tok.decode(&ids, true), "ababa");
        distinct.insert(ids);
    }
    assert!(
        distinct.len() >= 2,
        "expected FFBS to sample multiple distinct segmentations"
    );
}

#[test]
fn test_unigram_proto2_model_and_hf_json_roundtrip_and_security() {
    let cfg = UnigramConfig {
        bos_id: Some(1),
        eos_id: Some(2),
        ..UnigramConfig::default()
    };
    let tok = UnigramTokenizer::from_parts(sample_vocab_with_bytes(), cfg).unwrap();

    // Proto2 .model wire roundtrip
    let model_bytes = tok.to_spm_model_bytes();
    let tok2 = UnigramTokenizer::from_spm_model_bytes(&model_bytes).unwrap();
    assert_eq!(tok.vocab_size(), tok2.vocab_size());
    assert_eq!(tok.encode("there 🚀 123"), tok2.encode("there 🚀 123"));
    assert_eq!(tok2.config().bos_id, Some(1));
    assert_eq!(tok2.config().eos_id, Some(2));

    // HF tokenizer.json roundtrip
    let json_str = tok.to_hf_json_str().unwrap();
    let tok3 = UnigramTokenizer::from_hf_json_str(&json_str).unwrap();
    assert_eq!(tok.vocab_size(), tok3.vocab_size());
    assert_eq!(
        tok3.decode(&tok3.encode("there 🚀 123"), true),
        "there 🚀 123"
    );

    // Malformed Proto2 security guards: truncated varint, unsupported wire type 3, empty buf
    assert!(parse_spm_model_bytes(&[]).is_err());
    assert!(
        parse_spm_model_bytes(&[
            0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01
        ])
        .is_err()
    );
    assert!(parse_spm_model_bytes(&[(1 << 3) | 3]).is_err());
}

#[test]
fn test_unigram_em_digamma_trainer_and_string_tensor_roundtrip() {
    // Verify Digamma accuracy
    #[allow(clippy::approx_constant)]
    let gamma = 0.5772156649015329f64;
    assert!((digamma(1.0) - (-gamma)).abs() < 1e-11);
    assert!((digamma(2.0) - (1.0 - gamma)).abs() < 1e-11);

    let corpus = [
        "the quick brown fox jumps over the lazy dog",
        "sentencepiece unigram language model trains with expectation maximization",
        "the fox and the dog share subword tokens cleanly in 2026 🚀",
    ];
    let st = StringTensor::try_from_str_slice(&corpus).unwrap();
    let trained = UnigramTokenizer::train_from_string_tensor(
        &st,
        340,
        vec!["<pad>".into()],
        UnigramConfig::default(),
    )
    .unwrap();
    assert!(trained.vocab_size() <= 340);

    let (flat, offsets) = trained.encode_string_tensor_flat(&st);
    let dec = trained
        .decode_flat_to_string_tensor(&flat, &offsets, true)
        .unwrap();
    for (i, &orig) in corpus.iter().enumerate() {
        assert_eq!(dec.get(i).unwrap(), orig);
    }
}

#[test]
#[ignore]
fn bench_unigram_viterbi_release() {
    use std::time::Instant;

    let corpus = [
        "the quick brown fox jumps over the lazy dog and runs fast ",
        "sentencepiece unigram language model uses viterbi dynamic programming ",
    ];
    let tok =
        UnigramTokenizer::train_from_texts(&corpus, 512, vec![], UnigramConfig::default()).unwrap();
    let base = corpus[0].repeat(1750); // ~101.5 KB
    let docs: Vec<String> = (0..64).map(|_| base.clone()).collect();
    let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let total_mb = (docs.len() * base.len()) as f64 / 1e6;

    let t1 = Instant::now();
    let mut st_toks = 0usize;
    for s in &refs {
        st_toks += tok.encode(s).len();
    }
    let st_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let threads = rayon::current_num_threads();
    let t2 = Instant::now();
    let (mt_flat, _) = tok.encode_batch_flat(&refs);
    let mt_ms = t2.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(st_toks, mt_flat.len());

    println!(
        "Unigram Viterbi 64x100KB ({total_mb:.1} MB) | 1T: {st_ms:.2} ms ({:.1} MB/s) | MT({threads}T): {mt_ms:.2} ms ({:.1} MB/s, {:.2}x)",
        total_mb / (st_ms / 1000.0),
        total_mb / (mt_ms / 1000.0),
        st_ms / mt_ms
    );
}
