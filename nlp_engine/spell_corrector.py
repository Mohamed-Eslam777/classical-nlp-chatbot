"""Minimum Edit Distance (Levenshtein) spell corrector with DP backtracing."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
from typing import Any

from nltk.corpus import wordnet


class SpellCorrector:
    """Classical DP Levenshtein spell corrector (insert=1, delete=1, sub=1, match=0).

    For any out-of-vocabulary alphabetic token (excluding numbers and extracted
    entities), searches the domain vocabulary for the closest word within
    ``max_distance`` (default 2) and returns the full DP alignment backtrace.
    """

    WORD_OR_OTHER_RE = re.compile(r"[A-Za-z]+|\d+(?:/\d+)*|[^\w\s]|\s+")
    ALPHA_ONLY_RE = re.compile(r"^[A-Za-z]+$")
    COURSE_LIKE_RE = re.compile(r"^[A-Za-z]{2,4}-?\d{3}$")

    def __init__(
        self,
        vocabulary: set[str] | list[str] | None = None,
        word_frequencies: dict[str, int] | None = None,
        max_distance: int = 2,
    ) -> None:
        self.max_distance = max_distance
        self.vocabulary: set[str] = {w.strip().lower() for w in (vocabulary or []) if w.strip()}
        self.word_frequencies: Counter[str] = Counter(
            {k.lower(): int(v) for k, v in (word_frequencies or {}).items()}
        )

    @classmethod
    def from_file(
        cls,
        vocab_path: str | Path,
        word_frequencies: dict[str, int] | None = None,
        max_distance: int = 2,
    ) -> "SpellCorrector":
        """Load domain vocabulary from a newline-delimited dictionary file."""
        path = Path(vocab_path)
        words: set[str] = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                token = line.strip().lower()
                if token and not token.startswith("#"):
                    words.add(token)
        return cls(
            vocabulary=words,
            word_frequencies=word_frequencies,
            max_distance=max_distance,
        )

    def add_words(self, words: list[str] | set[str], weight: int = 1) -> None:
        """Add known domain words and optional frequency weights."""
        for word in words:
            cleaned = word.strip().lower()
            if cleaned and self.ALPHA_ONLY_RE.match(cleaned):
                self.vocabulary.add(cleaned)
                self.word_frequencies[cleaned] += weight

    @staticmethod
    def compute_med_with_backtrace(
        source: str, target: str, include_matrix: bool = True
    ) -> dict[str, Any]:
        """Compute Levenshtein edit distance via O(nm) DP and backtrace alignment.

        Costs:
          - match: 0
          - substitute: 1
          - insert: 1
          - delete: 1
        """
        n = len(source)
        m = len(target)
        dp: list[list[int]] = [[0] * (m + 1) for _ in range(n + 1)]

        for i in range(n + 1):
            dp[i][0] = i
        for j in range(m + 1):
            dp[0][j] = j

        for i in range(1, n + 1):
            s_ch = source[i - 1]
            row_prev = dp[i - 1]
            row_curr = dp[i]
            for j in range(1, m + 1):
                t_ch = target[j - 1]
                sub_cost = 0 if s_ch == t_ch else 1
                row_curr[j] = min(
                    row_prev[j] + 1,          # deletion
                    row_curr[j - 1] + 1,      # insertion
                    row_prev[j - 1] + sub_cost,  # match or substitution
                )

        # Backtrace from (n, m) to (0, 0)
        steps_reversed: list[dict[str, Any]] = []
        path_reversed: list[list[int]] = [[n, m]]
        backtrace_arrows: dict[str, dict[str, Any]] = {
            "0,0": {"arrow": "•", "op": "start", "from": [0, 0], "to": None}
        }
        i, j = n, m
        while i > 0 or j > 0:
            if i > 0 and j > 0:
                is_match = source[i - 1] == target[j - 1]
                diag_cost = dp[i - 1][j - 1] + (0 if is_match else 1)
                if dp[i][j] == diag_cost:
                    op_name = "match" if is_match else "substitute"
                    steps_reversed.append(
                        {
                            "op": op_name,
                            "source_char": source[i - 1],
                            "target_char": target[j - 1],
                            "cost": 0 if is_match else 1,
                        }
                    )
                    backtrace_arrows[f"{i},{j}"] = {
                        "arrow": "↖",
                        "op": op_name,
                        "from": [i, j],
                        "to": [i - 1, j - 1],
                    }
                    i -= 1
                    j -= 1
                    path_reversed.append([i, j])
                    continue

            if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
                steps_reversed.append(
                    {
                        "op": "delete",
                        "source_char": source[i - 1],
                        "target_char": "-",
                        "cost": 1,
                    }
                )
                backtrace_arrows[f"{i},{j}"] = {
                    "arrow": "↑",
                    "op": "delete",
                    "from": [i, j],
                    "to": [i - 1, j],
                }
                i -= 1
                path_reversed.append([i, j])
            else:
                steps_reversed.append(
                    {
                        "op": "insert",
                        "source_char": "-",
                        "target_char": target[j - 1],
                        "cost": 1,
                    }
                )
                backtrace_arrows[f"{i},{j}"] = {
                    "arrow": "←",
                    "op": "insert",
                    "from": [i, j],
                    "to": [i, j - 1],
                }
                j -= 1
                path_reversed.append([i, j])

        backtrace = list(reversed(steps_reversed))
        backtrace_path = list(reversed(path_reversed))
        aligned_source = " ".join(step["source_char"] for step in backtrace)
        aligned_target = " ".join(step["target_char"] for step in backtrace)
        op_codes = " ".join(step["op"][0].upper() for step in backtrace)

        result: dict[str, Any] = {
            "distance": dp[n][m],
            "backtrace": backtrace,
            "backtrace_path": backtrace_path,
            "backtrace_arrows": backtrace_arrows,
            "alignment": {
                "source": aligned_source,
                "target": aligned_target,
                "operations": op_codes,
            },
        }
        if include_matrix:
            result["dp_matrix"] = dp
        return result

    @staticmethod
    def _is_english_word(word: str) -> bool:
        """True if WordNet knows ``word``, directly or as an inflection (morphy)."""
        try:
            return wordnet.morphy(word) is not None
        except LookupError:
            # WordNet data unavailable (offline): rely on the domain vocabulary only
            return False

    def correct_word(self, token: str) -> dict[str, Any]:
        """Find closest dictionary word within ``max_distance`` for an OOV token."""
        lower = token.lower()

        if (
            not self.ALPHA_ONLY_RE.match(lower)
            or lower in self.vocabulary
            or len(lower) <= 1
            or self._is_english_word(lower)
        ):
            return {
                "original": token,
                "corrected": token,
                "changed": False,
                "in_vocabulary": lower in self.vocabulary,
                "edit_distance": 0,
                "backtrace": [],
                "backtrace_path": [],
                "backtrace_arrows": {},
                "alignment": None,
                "dp_matrix": None,
            }

        allowed_dist = 1 if len(lower) == 2 else self.max_distance
        best_candidate: str | None = None
        best_score: tuple[int, int, int, int, str] | None = None

        for candidate in sorted(self.vocabulary):
            if abs(len(candidate) - len(lower)) > allowed_dist:
                continue
            dist = self._edit_distance_only(lower, candidate)
            if dist <= allowed_dist:
                freq = self.word_frequencies.get(candidate, 0)
                same_prefix = 1 if candidate[0] == lower[0] else 0
                same_suffix = 1 if candidate[-1] == lower[-1] else 0
                # Minimize distance; maximize corpus frequency, matching boundary chars
                score = (dist, -freq, -(same_prefix + same_suffix), abs(len(candidate) - len(lower)), candidate)
                if best_score is None or score < best_score:
                    best_score = score
                    best_candidate = candidate

        if best_candidate is None:
            return {
                "original": token,
                "corrected": token,
                "changed": False,
                "in_vocabulary": False,
                "edit_distance": None,
                "backtrace": [],
                "backtrace_path": [],
                "backtrace_arrows": {},
                "alignment": None,
                "dp_matrix": None,
            }

        med_details = self.compute_med_with_backtrace(lower, best_candidate, include_matrix=True)
        return {
            "original": token,
            "corrected": best_candidate,
            "changed": True,
            "in_vocabulary": False,
            "edit_distance": med_details["distance"],
            "backtrace": med_details["backtrace"],
            "backtrace_path": med_details["backtrace_path"],
            "backtrace_arrows": med_details["backtrace_arrows"],
            "alignment": med_details["alignment"],
            "dp_matrix": med_details["dp_matrix"],
        }

    def correct_text(
        self,
        text: str,
        protected_spans: list[tuple[int, int]] | None = None,
        protected_values: set[str] | None = None,
    ) -> dict[str, Any]:
        """Spell-correct OOV words in ``text`` while preserving entities and numbers.

        Protected character spans (from RegexExtractor) and entity strings are
        never altered.
        """
        protected_spans = protected_spans or []
        protected_lower = {v.lower() for v in (protected_values or set())}

        rebuilt_parts: list[str] = []
        corrections: list[dict[str, Any]] = []
        oov_unchanged: list[str] = []

        for match in self.WORD_OR_OTHER_RE.finditer(text):
            chunk = match.group(0)
            start, end = match.span()

            if self._overlaps((start, end), protected_spans):
                rebuilt_parts.append(chunk)
                continue

            if not self.ALPHA_ONLY_RE.match(chunk):
                rebuilt_parts.append(chunk)
                continue

            lower = chunk.lower()
            if lower in protected_lower or self.COURSE_LIKE_RE.match(chunk):
                rebuilt_parts.append(chunk)
                continue

            info = self.correct_word(chunk)
            if info["changed"]:
                corrected = self._preserve_casing(chunk, info["corrected"])
                info["corrected"] = corrected
                corrections.append(info)
                rebuilt_parts.append(corrected)
            else:
                if not info["in_vocabulary"] and len(lower) > 1:
                    oov_unchanged.append(chunk)
                rebuilt_parts.append(chunk)

        return {
            "original_text": text,
            "corrected_text": "".join(rebuilt_parts),
            "corrections": corrections,
            "oov_unchanged": oov_unchanged,
        }

    @staticmethod
    def _edit_distance_only(source: str, target: str) -> int:
        """Fast O(nm) Levenshtein distance calculation without matrix retention."""
        n, m = len(source), len(target)
        if n < m:
            source, target = target, source
            n, m = m, n

        prev = list(range(m + 1))
        for i in range(1, n + 1):
            curr = [i] + [0] * m
            s_ch = source[i - 1]
            for j in range(1, m + 1):
                cost = 0 if s_ch == target[j - 1] else 1
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            prev = curr
        return prev[m]

    @staticmethod
    def _overlaps(span: tuple[int, int], protected_spans: list[tuple[int, int]]) -> bool:
        return any(not (span[1] <= s or span[0] >= e) for s, e in protected_spans)

    @staticmethod
    def _preserve_casing(original: str, corrected: str) -> str:
        if original.isupper() and len(original) > 1:
            return corrected.upper()
        if original[0].isupper():
            return corrected.capitalize()
        return corrected
