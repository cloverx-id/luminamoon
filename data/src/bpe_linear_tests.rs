//! Unit and adversarial tests for linear-time BacktrackBpe and O(N log N) HeapBpe.

use crate::bpe_cache::{TokenizerConfig, heap_bpe_merge_into_work};
use crate::bpe_pretok::PreTokenizerMode;
use crate::bpe_tokenizer::FastBPETokenizer;
use crate::bpe_train::train_bpe_corpus;

fn make_tokenizer(
    merge_specs: &[(&[u8], &[u8])],
    extra_unreachable: &[&[u8]],
    pretokenizer: PreTokenizerMode,
) -> FastBPETokenizer {
    let mut vocab: Vec<(Vec<u8>, u32)> = (0u8..=255).map(|b| (vec![b], b as u32)).collect();
    let mut by_bytes = hashbrown::HashMap::new();
    for (raw, id) in &vocab {
        by_bytes.insert(raw.clone(), *id);
    }
    let mut ensure = |bs: &[u8]| -> u32 {
        if let Some(&id) = by_bytes.get(bs) {
            return id;
        }
        let id = vocab.len() as u32;
        vocab.push((bs.to_vec(), id));
        by_bytes.insert(bs.to_vec(), id);
        id
    };

    let mut merges = Vec::with_capacity(merge_specs.len());
    for &(lb, rb) in merge_specs {
        let l = ensure(lb);
        let r = ensure(rb);
        let mut combined = lb.to_vec();
        combined.extend_from_slice(rb);
        let m = ensure(&combined);
        merges.push((l, r, m));
    }
    for &u in extra_unreachable {
        ensure(u);
    }

    let cfg = TokenizerConfig {
        pretokenizer,
        ..TokenizerConfig::default()
    };
    FastBPETokenizer::from_parts(vocab, merges, vec![], cfg).unwrap()
}

#[test]
fn test_linear_bpe_same_symbol_tie_breaking_and_long_piece() {
    let rule_sets: [&[(&[u8], &[u8])]; 3] = [
        &[(b"a", b"a"), (b"aa", b"a")],
        &[(b"a", b"a"), (b"aa", b"aa")],
        &[(b"a", b"a"), (b"a", b"aa")],
    ];
    for rules in rule_sets {
        let tok = make_tokenizer(rules, &[], PreTokenizerMode::None);
        assert!(tok.uses_linear_bpe());

        // Verify parity across short (<= 24) and long (> 2048) pieces with no chunk seam bug.
        for &k in &[1usize, 2, 3, 4, 5, 25, 64, 2047, 2048, 2049, 5000] {
            let s = "a".repeat(k);
            let ids = tok.encode(&s);
            assert_eq!(tok.decode(&ids, false), s);
            // Verify against independent heap_bpe oracle:
            let mut has_byte = [false; 256];
            let mut byte_to_id = [0u32; 256];
            for b in 0..256usize {
                has_byte[b] = true;
                byte_to_id[b] = b as u32;
            }
            let mut pair_ranks = crate::bpe_cache::FastMap::default();
            for (rk, &(l, r, m)) in tok.merges_slice().iter().enumerate() {
                pair_ranks.insert(crate::bpe_cache::pair_key(l, r), (rk as u32, m));
            }
            let mut ref_ids = Vec::new();
            heap_bpe_merge_into_work(
                s.as_bytes(),
                &has_byte,
                &byte_to_id,
                None,
                &pair_ranks,
                &mut ref_ids,
            );
            assert_eq!(ids, ref_ids, "mismatch at k={k}");
        }
    }
}

#[test]
fn test_linear_bpe_rejects_improper_gemma3_and_uses_heap_fallback() {
    // Minimal improper counterexample: (aa, a) has lower rank than (a, a).
    let tok = make_tokenizer(&[(b"aa", b"a"), (b"a", b"a")], &[], PreTokenizerMode::None);
    assert!(
        !tok.uses_linear_bpe(),
        "improper vocabulary must fall back to heap BPE"
    );
    let ids = tok.encode("aaaa");
    let pieces: Vec<Vec<u8>> = ids
        .iter()
        .map(|&id| tok.token_bytes_pub(id).to_vec())
        .collect();
    assert_eq!(pieces, vec![b"aaa".to_vec(), b"a".to_vec()]);
}

#[test]
fn test_linear_bpe_filters_unreachable_tokens() {
    // (a, b) rank 1, (b, c) rank 2, (a, bc) rank 3 -> (a, bc) is unreachable on "abc".
    let tok = make_tokenizer(
        &[(b"a", b"b"), (b"b", b"c"), (b"a", b"bc")],
        &[b"xyz_unreachable"],
        PreTokenizerMode::None,
    );
    assert!(tok.uses_linear_bpe());
    let ids = tok.encode("abcxyz_unreachable");
    let pieces: Vec<Vec<u8>> = ids
        .iter()
        .map(|&id| tok.token_bytes_pub(id).to_vec())
        .collect();
    assert_eq!(pieces[0], b"ab");
    assert_eq!(pieces[1], b"c");
    assert_eq!(tok.decode(&ids, false), "abcxyz_unreachable");
}

#[test]
fn test_linear_bpe_superbpe_100kb_continuous_no_2048_seam() {
    let corpus = [
        "the quick brown fox jumps over the lazy dog and runs fast ",
        "linear time byte pair encoding eliminates quadratic stalls ",
    ];
    let trained = train_bpe_corpus(
        corpus.len(),
        |i| corpus.get(i).copied(),
        320,
        1,
        vec![],
        TokenizerConfig {
            pretokenizer: PreTokenizerMode::None,
            ..TokenizerConfig::default()
        },
        Some(290),
    )
    .unwrap();
    assert!(trained.uses_linear_bpe());

    let long_text = corpus[0].repeat(1800); // > 100 KB continuous single piece
    let ids = trained.encode(&long_text);
    assert_eq!(trained.decode(&ids, false), long_text);

    // Must match unchunked O(N log N) heap BPE with zero 2048-byte seam artifacts.
    let mut has_byte = [false; 256];
    let mut byte_to_id = [0u32; 256];
    for b in 0..256usize {
        has_byte[b] = true;
        byte_to_id[b] = b as u32;
    }
    let mut pair_ranks = crate::bpe_cache::FastMap::default();
    for (rk, &(l, r, m)) in trained.merges_slice().iter().enumerate() {
        pair_ranks.insert(crate::bpe_cache::pair_key(l, r), (rk as u32, m));
    }
    let mut ref_ids = Vec::new();
    heap_bpe_merge_into_work(
        long_text.as_bytes(),
        &has_byte,
        &byte_to_id,
        None,
        &pair_ranks,
        &mut ref_ids,
    );
    assert_eq!(ids, ref_ids);
}

#[test]
#[ignore]
fn bench_linear_bpe_scaling_release() {
    use std::time::Instant;

    let tok = make_tokenizer(
        &[(b"a", b"a"), (b"aa", b"aa"), (b"aaaa", b"aaaa")],
        &[],
        PreTokenizerMode::None,
    );
    let mut has_byte = [false; 256];
    let mut byte_to_id = [0u32; 256];
    for b in 0..256usize {
        has_byte[b] = true;
        byte_to_id[b] = b as u32;
    }
    let mut pair_ranks = crate::bpe_cache::FastMap::default();
    for (rk, &(l, r, m)) in tok.merges_slice().iter().enumerate() {
        pair_ranks.insert(crate::bpe_cache::pair_key(l, r), (rk as u32, m));
    }

    for &n in &[10_000usize, 100_000, 500_000] {
        let s = "a".repeat(n);
        let t0 = Instant::now();
        let ids = tok.encode(&s);
        let lin_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut work = Vec::new();
        let t1 = Instant::now();
        heap_bpe_merge_into_work(
            s.as_bytes(),
            &has_byte,
            &byte_to_id,
            None,
            &pair_ranks,
            &mut work,
        );
        let heap_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(ids, work);

        let lin_mbps = (n as f64 / 1e6) / (lin_ms / 1000.0);
        let heap_mbps = (n as f64 / 1e6) / (heap_ms / 1000.0);
        println!(
            "N={n:>7} | BacktrackBPE(1T): {lin_ms:>6.2} ms ({lin_mbps:>6.1} MB/s) | HeapBPE(1T): {heap_ms:>6.2} ms ({heap_mbps:>5.1} MB/s)"
        );
    }

    let threads = rayon::current_num_threads();
    let docs_adv: Vec<String> = (0..64).map(|_| "a".repeat(500_000)).collect();
    let refs_adv: Vec<&str> = docs_adv.iter().map(String::as_str).collect();
    let _ = tok.encode_batch_flat(&refs_adv[..4]);
    let t_adv = Instant::now();
    let (flat_adv, _) = tok.encode_batch_flat(&refs_adv);
    let adv_ms = t_adv.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Adversarial 64x500KB (32.0 MB) | MT({threads}T): {adv_ms:.2} ms ({:.1} MB/s, {} toks)",
        32.0 / (adv_ms / 1000.0),
        flat_adv.len()
    );

    let corpus = [
        "the quick brown fox jumps over the lazy dog and runs fast ",
        "linear time byte pair encoding eliminates quadratic stalls ",
    ];
    let sbpe = train_bpe_corpus(
        corpus.len(),
        |i| corpus.get(i).copied(),
        320,
        1,
        vec![],
        TokenizerConfig {
            pretokenizer: PreTokenizerMode::None,
            ..TokenizerConfig::default()
        },
        Some(290),
    )
    .unwrap();
    let base = corpus[0].repeat(1750);
    let docs_sb: Vec<String> = (0..64).map(|_| base.clone()).collect();
    let refs_sb: Vec<&str> = docs_sb.iter().map(String::as_str).collect();
    let total_mb = (docs_sb.len() * base.len()) as f64 / 1e6;

    let t_st = Instant::now();
    let mut st_toks = 0usize;
    for s in &refs_sb {
        st_toks += sbpe.encode(s).len();
    }
    let st_ms = t_st.elapsed().as_secs_f64() * 1000.0;

    let t_mt = Instant::now();
    let (mt_flat, _) = sbpe.encode_batch_flat(&refs_sb);
    let mt_ms = t_mt.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(st_toks, mt_flat.len());
    println!(
        "SuperBPE 64x100KB ({total_mb:.1} MB) | 1T: {st_ms:.2} ms ({:.1} MB/s) | MT({threads}T): {mt_ms:.2} ms ({:.1} MB/s, {:.2}x)",
        total_mb / (st_ms / 1000.0),
        total_mb / (mt_ms / 1000.0),
        st_ms / mt_ms
    );
}
