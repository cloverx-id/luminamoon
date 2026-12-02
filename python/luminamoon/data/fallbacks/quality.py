from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

_TERMINAL_PUNCT = frozenset({".", "!", "?", '"', "'"})
_FINEWEB_SHORT_LINE_MAX_CHARS = 30


class QualityFilter:
    def __init__(
        self,
        min_chars: int | None = None,
        max_chars: int | None = None,
        min_words: int | None = None,
        min_entropy: float | None = None,
        max_repetition_ratio: float | None = None,
        max_symbol_ratio: float | None = None,
        min_punct_line_ratio: float | None = None,
        max_dup_line_char_ratio: float | None = None,
        max_short_line_ratio: float | None = None,
    ) -> None:
        self.min_chars = 0 if min_chars is None else int(min_chars)
        self.max_chars = 0 if max_chars is None else int(max_chars)
        self.min_words = 0 if min_words is None else int(min_words)
        self.min_entropy = 0.0 if min_entropy is None else float(min_entropy)
        self.max_repetition_ratio = 1.0 if max_repetition_ratio is None else float(max_repetition_ratio)
        self.max_symbol_ratio = 1.0 if max_symbol_ratio is None else float(max_symbol_ratio)
        self.min_punct_line_ratio = 0.0 if min_punct_line_ratio is None else float(min_punct_line_ratio)
        self.max_dup_line_char_ratio = 1.0 if max_dup_line_char_ratio is None else float(max_dup_line_char_ratio)
        self.max_short_line_ratio = 1.0 if max_short_line_ratio is None else float(max_short_line_ratio)

    @classmethod
    def for_pretraining(cls) -> QualityFilter:
        return cls(
            min_chars=20,
            max_chars=None,
            min_words=3,
            min_entropy=2.5,
            max_repetition_ratio=0.35,
            max_symbol_ratio=0.30,
        )

    @classmethod
    def for_fineweb(cls) -> QualityFilter:
        return cls(
            min_chars=20,
            max_chars=None,
            min_words=3,
            min_entropy=2.5,
            max_repetition_ratio=0.35,
            max_symbol_ratio=0.30,
            min_punct_line_ratio=0.12,
            max_dup_line_char_ratio=0.10,
            max_short_line_ratio=0.67,
        )

    def line_metrics(self, text: str) -> Tuple[float, float, float]:
        total_lines = 0
        punct_lines = 0
        short_lines = 0
        total_line_chars = 0
        dup_line_chars = 0
        seen: set[str] = set()
        for raw_line in text.replace("\r\n", "\n").split("\n"):
            line = raw_line.strip()
            if not line:
                continue
            total_lines += 1
            line_chars = len(line)
            total_line_chars += line_chars
            if line_chars <= _FINEWEB_SHORT_LINE_MAX_CHARS:
                short_lines += 1
            if line[-1] in _TERMINAL_PUNCT:
                punct_lines += 1
            if line in seen:
                dup_line_chars += line_chars
            else:
                seen.add(line)
        if total_lines == 0:
            return (0.0, 0.0, 0.0)
        punct_ratio = punct_lines / total_lines
        dup_ratio = 0.0 if total_line_chars == 0 else dup_line_chars / total_line_chars
        short_ratio = short_lines / total_lines
        return (float(punct_ratio), float(dup_ratio), float(short_ratio))

    def _char_stats(self, text: str) -> Tuple[float, float]:
        char_len = len(text)
        if char_len == 0:
            return (0.0, 0.0)
        counts: Dict[str, int] = {}
        visible = 0
        symbols = 0
        for ch in text:
            counts[ch] = counts.get(ch, 0) + 1
            if not ch.isspace():
                visible += 1
                if not ch.isalnum():
                    symbols += 1
        entropy = -sum((c / char_len) * math.log2(c / char_len) for c in counts.values())
        sym_ratio = 0.0 if visible == 0 else symbols / visible
        return (float(entropy), float(sym_ratio))

    @staticmethod
    def _repetition_ratio(words: Sequence[str]) -> float:
        word_count = len(words)
        if word_count < 4:
            return 0.0
        total_trigrams = word_count - 2
        unique_trigrams = len(
            {(words[i], words[i + 1], words[i + 2]) for i in range(total_trigrams)}
        )
        return float(1.0 - (unique_trigrams / total_trigrams))

    def compute_metrics(self, text: str) -> Tuple[int, int, float, float, float]:
        char_len = len(text)
        if char_len == 0:
            return (0, 0, 0.0, 0.0, 0.0)
        words = text.split()
        entropy, sym_ratio = self._char_stats(text)
        rep_ratio = self._repetition_ratio(words)
        return (char_len, len(words), entropy, rep_ratio, sym_ratio)

    def _line_bounds_pass(self, text: str) -> bool:
        need_punct = not math.isnan(self.min_punct_line_ratio) and self.min_punct_line_ratio > 0.0
        need_dup = not math.isnan(self.max_dup_line_char_ratio) and self.max_dup_line_char_ratio < 1.0
        need_short = not math.isnan(self.max_short_line_ratio) and self.max_short_line_ratio < 1.0
        if not (need_punct or need_dup or need_short):
            return True
        punct_ratio, dup_ratio, short_ratio = self.line_metrics(text)
        if need_punct and punct_ratio < self.min_punct_line_ratio:
            return False
        if need_dup and dup_ratio > self.max_dup_line_char_ratio:
            return False
        if need_short and short_ratio > self.max_short_line_ratio:
            return False
        return True

    def passes(self, text: str) -> bool:
        char_len = len(text)
        if self.min_chars > 0 and char_len < self.min_chars:
            return False
        if self.max_chars > 0 and char_len > self.max_chars:
            return False
        words: List[str] | None = None
        if self.min_words > 0:
            words = text.split()
            if len(words) < self.min_words:
                return False
        need_ent = not math.isnan(self.min_entropy) and self.min_entropy > 0.0
        need_sym = not math.isnan(self.max_symbol_ratio) and self.max_symbol_ratio < 1.0
        if need_ent or need_sym:
            entropy, sym_ratio = self._char_stats(text)
            if need_ent and entropy < self.min_entropy:
                return False
            if need_sym and sym_ratio > self.max_symbol_ratio:
                return False
        if not self._line_bounds_pass(text):
            return False
        if not math.isnan(self.max_repetition_ratio) and self.max_repetition_ratio < 1.0:
            if words is None:
                words = text.split()
            if self._repetition_ratio(words) > self.max_repetition_ratio:
                return False
        return True

    def is_high_quality(self, text: str) -> bool:
        return self.passes(text)

    def metrics(self, text: str) -> Tuple[int, int, float, float, float, bool]:
        char_len, word_count, entropy, rep_ratio, sym_ratio = self.compute_metrics(text)
        passed = (
            (self.min_chars == 0 or char_len >= self.min_chars)
            and (self.max_chars == 0 or char_len <= self.max_chars)
            and (self.min_words == 0 or word_count >= self.min_words)
            and (math.isnan(self.min_entropy) or self.min_entropy <= 0.0 or entropy >= self.min_entropy)
            and (
                math.isnan(self.max_repetition_ratio)
                or self.max_repetition_ratio >= 1.0
                or rep_ratio <= self.max_repetition_ratio
            )
            and (
                math.isnan(self.max_symbol_ratio)
                or self.max_symbol_ratio >= 1.0
                or sym_ratio <= self.max_symbol_ratio
            )
            and self._line_bounds_pass(text)
        )
        return (char_len, word_count, entropy, rep_ratio, sym_ratio, passed)

    def check(self, text: str) -> bool:
        return self.passes(text)

    def passes_batch(self, texts: Sequence[str]) -> List[bool]:
        return [self.passes(t) for t in texts]

    def filter_flags(self, texts: Sequence[str]) -> List[bool]:
        return [self.passes(t) for t in texts]

    def filter_batch(self, texts: Sequence[str]) -> List[str]:
        return [t for t in texts if self.passes(t)]

__all__ = ["QualityFilter"]
