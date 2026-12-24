use hashbrown::{HashMap, HashSet};
use rayon::prelude::*;

use crate::quality_fast::{ascii_char_word_stats, streaming_repetition_ratio_ascii};

#[derive(Debug, Clone)]
pub struct QualityConfig {
    pub min_chars: usize,
    pub max_chars: usize,
    pub min_words: usize,
    pub min_entropy: f64,
    pub max_repetition_ratio: f64,
    pub max_symbol_ratio: f64,
    pub min_punct_line_ratio: f64,
    pub max_dup_line_char_ratio: f64,
    pub max_short_line_ratio: f64,
}

impl Default for QualityConfig {
    fn default() -> Self {
        Self {
            min_chars: 0,
            max_chars: 0,
            min_words: 0,
            min_entropy: 0.0,
            max_repetition_ratio: 1.0,
            max_symbol_ratio: 1.0,
            min_punct_line_ratio: 0.0,
            max_dup_line_char_ratio: 1.0,
            max_short_line_ratio: 1.0,
        }
    }
}

impl QualityConfig {
    #[inline]
    pub fn fineweb_preset() -> Self {
        Self {
            min_chars: 20,
            max_chars: 0,
            min_words: 3,
            min_entropy: 2.5,
            max_repetition_ratio: 0.35,
            max_symbol_ratio: 0.30,
            min_punct_line_ratio: 0.12,
            max_dup_line_char_ratio: 0.10,
            max_short_line_ratio: 0.67,
        }
    }

    #[inline]
    fn needs_char_stats(&self) -> bool {
        (!self.min_entropy.is_nan() && self.min_entropy > 0.0)
            || (!self.max_symbol_ratio.is_nan() && self.max_symbol_ratio < 1.0)
    }

    #[inline]
    fn needs_repetition(&self) -> bool {
        !self.max_repetition_ratio.is_nan() && self.max_repetition_ratio < 1.0
    }

    #[inline]
    fn needs_line_heuristics(&self) -> bool {
        (!self.min_punct_line_ratio.is_nan() && self.min_punct_line_ratio > 0.0)
            || (!self.max_dup_line_char_ratio.is_nan() && self.max_dup_line_char_ratio < 1.0)
            || (!self.max_short_line_ratio.is_nan() && self.max_short_line_ratio < 1.0)
    }
}

const FINEWEB_SHORT_LINE_MAX_CHARS: usize = 30;
const ASCII_WS_CHARS: [char; 6] = [' ', '\t', '\n', '\x0b', '\x0c', '\r'];

#[inline]
fn is_ascii_ws(b: u8) -> bool {
    // Matches Unicode White_Space on ASCII (includes vertical tab 0x0b).
    matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

#[inline]
fn trim_ascii_ws(s: &str) -> &str {
    let bytes = s.as_bytes();
    let (mut start, mut end) = (0, bytes.len());
    while start < end && is_ascii_ws(bytes[start]) {
        start += 1;
    }
    while end > start && is_ascii_ws(bytes[end - 1]) {
        end -= 1;
    }
    &s[start..end]
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QualityMetrics {
    pub char_count: usize,
    pub word_count: usize,
    pub entropy: f64,
    pub repetition_ratio: f64,
    pub symbol_ratio: f64,
    pub punct_line_ratio: f64,
    pub dup_line_char_ratio: f64,
    pub short_line_ratio: f64,
    pub is_passed: bool,
}

#[inline]
fn line_heuristics_pass(
    punct_line_ratio: f64,
    dup_line_char_ratio: f64,
    short_line_ratio: f64,
    cfg: &QualityConfig,
) -> bool {
    let min_punct_ok = cfg.min_punct_line_ratio.is_nan()
        || cfg.min_punct_line_ratio <= 0.0
        || punct_line_ratio >= cfg.min_punct_line_ratio;
    let max_dup_ok = cfg.max_dup_line_char_ratio.is_nan()
        || cfg.max_dup_line_char_ratio >= 1.0
        || dup_line_char_ratio <= cfg.max_dup_line_char_ratio;
    let max_short_ok = cfg.max_short_line_ratio.is_nan()
        || cfg.max_short_line_ratio >= 1.0
        || short_line_ratio <= cfg.max_short_line_ratio;
    min_punct_ok && max_dup_ok && max_short_ok
}

/// Computes FineWeb line-level ratios `(punct_line_ratio, dup_line_char_ratio, short_line_ratio)`.
pub fn compute_line_heuristics(text: &str) -> (f64, f64, f64) {
    let ascii = text.is_ascii();
    let mut total_lines = 0usize;
    let mut punct_lines = 0usize;
    let mut short_lines = 0usize;
    let mut total_line_chars = 0usize;
    let mut dup_line_chars = 0usize;
    let mut seen: HashSet<&str> = HashSet::new();

    for raw_line in text.lines() {
        let line = if ascii {
            trim_ascii_ws(raw_line)
        } else {
            raw_line.trim()
        };
        if line.is_empty() {
            continue;
        }
        total_lines += 1;
        let line_chars = if ascii {
            line.len()
        } else {
            line.chars().count()
        };
        total_line_chars += line_chars;
        if line_chars <= FINEWEB_SHORT_LINE_MAX_CHARS {
            short_lines += 1;
        }
        let ends_punct = if ascii {
            matches!(
                line.as_bytes()[line.len() - 1],
                b'.' | b'!' | b'?' | b'"' | b'\''
            )
        } else {
            matches!(line.chars().next_back(), Some('.' | '!' | '?' | '"' | '\''))
        };
        if ends_punct {
            punct_lines += 1;
        }
        if !seen.insert(line) {
            dup_line_chars += line_chars;
        }
    }

    if total_lines == 0 {
        return (0.0, 0.0, 0.0);
    }
    let punct_ratio = (punct_lines as f64) / (total_lines as f64);
    let dup_ratio = if total_line_chars == 0 {
        0.0
    } else {
        (dup_line_chars as f64) / (total_line_chars as f64)
    };
    let short_ratio = (short_lines as f64) / (total_lines as f64);
    (punct_ratio, dup_ratio, short_ratio)
}

#[inline]
fn passes_bounds(m: &QualityMetrics, cfg: &QualityConfig) -> bool {
    let min_ent_ok =
        cfg.min_entropy.is_nan() || cfg.min_entropy <= 0.0 || m.entropy >= cfg.min_entropy;
    let max_rep_ok = cfg.max_repetition_ratio.is_nan()
        || cfg.max_repetition_ratio >= 1.0
        || m.repetition_ratio <= cfg.max_repetition_ratio;
    let max_sym_ok = cfg.max_symbol_ratio.is_nan()
        || cfg.max_symbol_ratio >= 1.0
        || m.symbol_ratio <= cfg.max_symbol_ratio;

    (cfg.min_chars == 0 || m.char_count >= cfg.min_chars)
        && (cfg.max_chars == 0 || m.char_count <= cfg.max_chars)
        && (cfg.min_words == 0 || m.word_count >= cfg.min_words)
        && min_ent_ok
        && max_rep_ok
        && max_sym_ok
        && line_heuristics_pass(
            m.punct_line_ratio,
            m.dup_line_char_ratio,
            m.short_line_ratio,
            cfg,
        )
}

/// Computes `(char_count, entropy, symbol_ratio)` in a single pass over ASCII or UTF-8 text.
fn single_pass_char_stats(text: &str) -> (usize, f64, f64) {
    if text.is_empty() {
        return (0, 0.0, 0.0);
    }

    if text.is_ascii() {
        let (_, entropy, symbol_ratio) = ascii_char_word_stats(text.as_bytes(), true);
        return (text.len(), entropy, symbol_ratio);
    }

    let mut char_count = 0usize;
    let mut visible = 0u64;
    let mut symbols = 0u64;
    let mut freq: HashMap<char, u64> = HashMap::new();
    for c in text.chars() {
        char_count += 1;
        *freq.entry(c).or_insert(0) += 1;
        if !c.is_whitespace() {
            visible += 1;
            if !c.is_alphanumeric() {
                symbols += 1;
            }
        }
    }
    let n = char_count as f64;
    let mut entropy = 0.0;
    for &count in freq.values() {
        let p = (count as f64) / n;
        entropy -= p * p.log2();
    }
    let symbol_ratio = if visible == 0 {
        0.0
    } else {
        (symbols as f64) / (visible as f64)
    };
    (char_count, entropy, symbol_ratio)
}

pub fn calculate_shannon_entropy(text: &str) -> f64 {
    single_pass_char_stats(text).1
}

pub fn calculate_repetition_ratio(words: &[&str]) -> f64 {
    if words.len() < 4 {
        return 0.0;
    }

    let total_trigrams = words.len() - 2;
    let mut unique_trigrams = HashSet::with_capacity(total_trigrams);

    for w in words.windows(3) {
        unique_trigrams.insert((w[0], w[1], w[2]));
    }

    1.0 - ((unique_trigrams.len() as f64) / (total_trigrams as f64))
}

pub fn calculate_symbol_ratio(text: &str) -> (usize, f64) {
    let mut symbols = 0usize;
    let mut visible = 0usize;
    for c in text.chars() {
        if !c.is_whitespace() {
            visible += 1;
            if !c.is_alphanumeric() {
                symbols += 1;
            }
        }
    }
    if visible == 0 {
        return (0, 0.0);
    }
    (visible, (symbols as f64) / (visible as f64))
}

/// Computes all quality metrics without short-circuiting so callers inspect true values.
pub fn compute_quality_metrics(text: &str, cfg: &QualityConfig) -> QualityMetrics {
    let ascii = text.is_ascii();
    let (char_count, entropy, symbol_ratio) = single_pass_char_stats(text);
    let words = collect_words(text, ascii);
    let (punct_line_ratio, dup_line_char_ratio, short_line_ratio) = compute_line_heuristics(text);
    let mut m = QualityMetrics {
        char_count,
        word_count: words.len(),
        entropy,
        repetition_ratio: calculate_repetition_ratio(&words),
        symbol_ratio,
        punct_line_ratio,
        dup_line_char_ratio,
        short_line_ratio,
        is_passed: false,
    };
    m.is_passed = passes_bounds(&m, cfg);
    m
}

#[inline]
fn char_len_fast(text: &str, ascii: bool) -> usize {
    if ascii {
        text.len()
    } else {
        text.chars().count()
    }
}

#[inline]
fn collect_words(text: &str, ascii: bool) -> Vec<&str> {
    if ascii {
        text.split(ASCII_WS_CHARS)
            .filter(|w| !w.is_empty())
            .collect()
    } else {
        text.split_whitespace().collect()
    }
}

impl QualityMetrics {
    #[inline]
    fn failed(char_count: usize, word_count: usize) -> Self {
        Self {
            char_count,
            word_count,
            entropy: 0.0,
            repetition_ratio: 0.0,
            symbol_ratio: 0.0,
            punct_line_ratio: 0.0,
            dup_line_char_ratio: 0.0,
            short_line_ratio: 0.0,
            is_passed: false,
        }
    }
}

/// Fast short-circuiting boolean filter ordered from cheapest to most expensive checks.
pub fn passes_quality_fast(text: &str, cfg: &QualityConfig) -> bool {
    let ascii = text.is_ascii();
    if cfg.min_chars > 0 || cfg.max_chars > 0 {
        let char_count = char_len_fast(text, ascii);
        if (cfg.min_chars > 0 && char_count < cfg.min_chars)
            || (cfg.max_chars > 0 && char_count > cfg.max_chars)
        {
            return false;
        }
    }
    if ascii {
        let bytes = text.as_bytes();
        let need_entropy = !cfg.min_entropy.is_nan() && cfg.min_entropy > 0.0;
        if cfg.min_words > 0 || cfg.needs_char_stats() {
            let (word_count, entropy, symbol_ratio) = ascii_char_word_stats(bytes, need_entropy);
            if (cfg.min_words > 0 && word_count < cfg.min_words)
                || (need_entropy && entropy < cfg.min_entropy)
                || (!cfg.max_symbol_ratio.is_nan()
                    && cfg.max_symbol_ratio < 1.0
                    && symbol_ratio > cfg.max_symbol_ratio)
            {
                return false;
            }
        }
        if cfg.needs_line_heuristics() {
            let (punct, dup, short) = compute_line_heuristics(text);
            if !line_heuristics_pass(punct, dup, short, cfg) {
                return false;
            }
        }
        if cfg.needs_repetition()
            && streaming_repetition_ratio_ascii(bytes) > cfg.max_repetition_ratio
        {
            return false;
        }
        return true;
    }

    if cfg.min_words > 0 && text.split_whitespace().count() < cfg.min_words {
        return false;
    }
    if cfg.needs_char_stats() {
        let (_, entropy, symbol_ratio) = single_pass_char_stats(text);
        if (!cfg.min_entropy.is_nan() && cfg.min_entropy > 0.0 && entropy < cfg.min_entropy)
            || (!cfg.max_symbol_ratio.is_nan()
                && cfg.max_symbol_ratio < 1.0
                && symbol_ratio > cfg.max_symbol_ratio)
        {
            return false;
        }
    }
    if cfg.needs_line_heuristics() {
        let (punct, dup, short) = compute_line_heuristics(text);
        if !line_heuristics_pass(punct, dup, short, cfg) {
            return false;
        }
    }
    if cfg.needs_repetition() {
        let words = collect_words(text, false);
        if calculate_repetition_ratio(&words) > cfg.max_repetition_ratio {
            return false;
        }
    }
    true
}

/// Fast short-circuiting filter evaluation returning `QualityMetrics`.
pub fn evaluate_quality(text: &str, cfg: &QualityConfig) -> QualityMetrics {
    let ascii = text.is_ascii();
    let char_count = char_len_fast(text, ascii);
    if (cfg.min_chars > 0 && char_count < cfg.min_chars)
        || (cfg.max_chars > 0 && char_count > cfg.max_chars)
    {
        return QualityMetrics::failed(char_count, 0);
    }
    let words = collect_words(text, ascii);
    let word_count = words.len();
    if cfg.min_words > 0 && word_count < cfg.min_words {
        return QualityMetrics::failed(char_count, word_count);
    }
    let (_, entropy, symbol_ratio) = single_pass_char_stats(text);
    let (punct_line_ratio, dup_line_char_ratio, short_line_ratio) = if cfg.needs_line_heuristics() {
        compute_line_heuristics(text)
    } else {
        (0.0, 0.0, 0.0)
    };
    let mut m = QualityMetrics {
        char_count,
        word_count,
        entropy,
        repetition_ratio: calculate_repetition_ratio(&words),
        symbol_ratio,
        punct_line_ratio,
        dup_line_char_ratio,
        short_line_ratio,
        is_passed: false,
    };
    m.is_passed = passes_bounds(&m, cfg);
    m
}

pub fn filter_quality_batch_parallel(texts: &[String], cfg: &QualityConfig) -> Vec<bool> {
    texts
        .par_iter()
        .map(|t| passes_quality_fast(t, cfg))
        .collect()
}
