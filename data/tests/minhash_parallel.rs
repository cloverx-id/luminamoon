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
