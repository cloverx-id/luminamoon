use luminamoon_dataloader::minhash::{MinHashDeduplicator, MinHashSignature};
use luminamoon_dataloader::string_tensor::StringTensor;

#[test]
fn test_minhash_num_perm_one_no_panic() {
    let sig = MinHashSignature::compute_char_shingles("hello world test input", 5, 1);
    assert_eq!(sig.values.len(), 1);
    assert!(!sig.is_empty_doc);
}

#[test]
fn test_minhash_parallel_lsh_batch_and_string_tensor_parity() {
    let mut base: Vec<String> = Vec::with_capacity(200);
    for i in 0..200 {
        let mut s = format!("doc_{i:04}_header ");
        for j in 0..40 {
            let v = (i * 131 + j * 17 + 7) % 4096;
            s.push_str(&format!("w{v:04} "));
        }
        base.push(s);
    }

    let mut mix = base.clone();
    // 40 identical duplicates
    mix.extend(base.iter().take(40).cloned());
    // 40 near-duplicates (minor suffix tweak)
    for d in base.iter().skip(40).take(40) {
        let mut near = d.clone();
        near.push_str("tail");
        mix.push(near);
    }

    let mut dedup_list = MinHashDeduplicator::new(0.85, 5, 128);
    let kept_list = dedup_list.filter_batch(&mix);

    let mut dedup_owned = MinHashDeduplicator::new(0.85, 5, 128);
    let kept_owned = dedup_owned.filter_batch_owned(mix.clone());

    let st = StringTensor::from_strings(&mix);
    let mut dedup_st = MinHashDeduplicator::new(0.85, 5, 128);
    let kept_st = dedup_st.filter_string_tensor(&st);

    assert_eq!(kept_list.len(), 200);
    assert_eq!(kept_list, kept_owned);
    assert_eq!(kept_list, kept_st.to_vec());
    assert_eq!(dedup_st.count(), 200);
}

#[test]
fn test_minhash_threshold_zero_batch_consistency() {
    let docs: Vec<String> = (0..150)
        .map(|i| format!("unique_document_number_{i}_with_distinct_tokens_{}", i * 97))
        .collect();

    let mut dedup = MinHashDeduplicator::new(0.0, 5, 64);
    let kept1 = dedup.filter_batch(&docs);
    assert_eq!(kept1.len(), 1);
    assert_eq!(kept1[0], docs[0]);

    let kept2 = dedup.filter_batch(&docs[1..]);
    assert!(kept2.is_empty());
    assert_eq!(dedup.count(), 1);
}

#[test]
fn test_minhash_parallel_batch_matches_sequential_on_band_collisions() {
    // Seed both deduplicators past the 128-doc brute-force cutoff so both execute pure LSH.
    let seed_docs: Vec<String> = (0..140)
        .map(|i| format!("seed_corpus_entry_{i:04}_distinct_token_{}_end", i * 997))
        .collect();

    // Shared boilerplate prefixes force benign intra-batch band collisions among distinct docs,
    // followed by true duplicates of later survivors within the same parallel batch.
    let mut docs: Vec<String> = Vec::with_capacity(260);
    let prefix = "shared_template_header_alpha_beta_gamma_delta_epsilon ";
    for i in 0..160 {
        docs.push(format!("{prefix}unique_payload_{i:04}_variant_{}", i * 31));
    }
    for i in 50..150 {
        docs.push(docs[i].clone());
    }

    for &threshold in &[0.85, 0.95, 1.0] {
        let mut seq = MinHashDeduplicator::new(threshold, 5, 64);
        let mut par = MinHashDeduplicator::new(threshold, 5, 64);
        for s in &seed_docs {
            seq.is_unique(s);
            par.is_unique(s);
        }

        let expected: Vec<String> = docs.iter().filter(|d| seq.is_unique(d)).cloned().collect();
        let actual = par.filter_batch(&docs);

        assert_eq!(
            actual, expected,
            "Parallel filter_batch diverged from sequential is_unique at threshold={threshold}"
        );
    }
}
