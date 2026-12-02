use luminamoon_dataloader::quality::{
    QualityConfig, compute_line_heuristics, compute_quality_metrics, evaluate_quality,
    passes_quality_fast,
};

#[test]
fn test_quality_fineweb_heuristics_and_fast_parity() {
    let fw = QualityConfig::fineweb_preset();
    let good_prose = "First full sentence explaining how distributed training works across nodes.\nSecond full sentence covering checkpoint recovery and deterministic replay.";
    let no_punct_lines = "Header line without punctuation at the end of this first sentence\nAnother long line that still has no terminal punctuation anywhere";
    let dup_lines = "Repeated boilerplate navigation line that is longer than thirty characters.\nRepeated boilerplate navigation line that is longer than thirty characters.\nOne unique ending sentence that is also longer than thirty characters.";
    let short_menu = "Home\nAbout\nContact\nPricing\nDocs\nBlog\nSign in\nThis is one normal sentence that is longer than thirty characters.";
    let unicode_prose = "Kalimat pertama dalam bahasa Indonesia tentang pelatihan model bahasa besar.\nKalimat kedua membahas penyimpanan checkpoint dan efisiensi memori.";

    for sample in [
        good_prose,
        no_punct_lines,
        dup_lines,
        short_menu,
        unicode_prose,
    ] {
        let fast = passes_quality_fast(sample, &fw);
        let eval = evaluate_quality(sample, &fw).is_passed;
        let full = compute_quality_metrics(sample, &fw).is_passed;
        assert_eq!(fast, eval, "fast vs eval mismatch on sample");
        assert_eq!(fast, full, "fast vs full mismatch on sample");
    }

    assert!(passes_quality_fast(good_prose, &fw));
    assert!(passes_quality_fast(unicode_prose, &fw));
    assert!(!passes_quality_fast(no_punct_lines, &fw));
    assert!(!passes_quality_fast(dup_lines, &fw));
    assert!(!passes_quality_fast(short_menu, &fw));

    let (punct, dup, short) = compute_line_heuristics(short_menu);
    assert!((punct - 0.125).abs() < 1e-9);
    assert!(dup.abs() < 1e-9);
    assert!((short - 0.875).abs() < 1e-9);

    // Vertical tab (\x0b) must be treated as whitespace in ASCII fast-paths just like Unicode.
    let vtab_ascii = "hello world.\x0b\nsecond line here.";
    let vtab_unicode = "hello world.\x0b\nsecond line heré.";
    assert_eq!(
        compute_line_heuristics(vtab_ascii),
        compute_line_heuristics(vtab_unicode)
    );
    let min_w_cfg = QualityConfig {
        min_words: 3,
        ..Default::default()
    };
    assert!(passes_quality_fast("alpha\x0bbeta\x0bgamma", &min_w_cfg));
    let m_vtab = compute_quality_metrics("abcdef\x0b", &QualityConfig::default());
    assert_eq!(m_vtab.symbol_ratio, 0.0);
}
