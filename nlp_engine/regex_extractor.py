"""Regex-based structured entity extraction and text cleaning module."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
import re
from typing import Any


@dataclass(frozen=True)
class ExtractedEntity:
    """Represents a single regex-matched entity with captured groups."""

    entity_type: str
    value: str
    raw_match: str
    start: int
    end: int
    groups: dict[str, str]
    pattern_name: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RegexExtractor:
    """Extracts course codes, 7-digit student IDs, emails, and DD/MM/YYYY dates.

    Uses Python's ``re`` module with boundary/string anchors and named capturing
    groups for both span extraction and strict full-string validation.
    """

    # Strictly anchored (^...$) patterns for token/field validation
    COURSE_CODE_STRICT_RE = re.compile(
        r"^(?P<department>[A-Za-z]{2,4})-?(?P<number>\d{3})$"
    )
    STUDENT_ID_STRICT_RE = re.compile(r"^(?P<student_id>\d{7})$")
    EMAIL_STRICT_RE = re.compile(
        r"^(?P<local>[A-Za-z0-9._%+-]+)@(?P<domain>[A-Za-z0-9.-]+\.(?P<tld>[A-Za-z]{2,}))$"
    )
    DATE_STRICT_RE = re.compile(
        r"^(?P<day>0[1-9]|[12]\d|3[01])/(?P<month>0[1-9]|1[0-2])/(?P<year>(?:19|20)\d{2})$"
    )

    # Extraction patterns using word-boundary and lookaround anchors
    COURSE_CODE_RE = re.compile(
        r"\b(?P<department>[A-Za-z]{2,4})-?(?P<number>\d{3})\b"
    )
    STUDENT_ID_RE = re.compile(
        r"(?<![\d/.-])\b(?P<student_id>\d{7})\b(?![\d/.-])"
    )
    EMAIL_RE = re.compile(
        r"(?<![A-Za-z0-9._%+-])(?P<local>[A-Za-z0-9._%+-]+)@"
        r"(?P<domain>[A-Za-z0-9.-]+\.(?P<tld>[A-Za-z]{2,}))\b"
    )
    DATE_RE = re.compile(
        r"(?<!\d)(?P<day>0[1-9]|[12]\d|3[01])/"
        r"(?P<month>0[1-9]|1[0-2])/"
        r"(?P<year>(?:19|20)\d{2})(?!\d)"
    )

    MULTISPACE_RE = re.compile(r"\s+")
    TRAILING_PUNCT_RE = re.compile(r"^\s+|\s+$")

    def __init__(
        self,
        departments: set[str] | None = None,
        course_titles: dict[str, str] | None = None,
    ) -> None:
        """``departments``: known prefixes that may be written with a space ("AI 301").
        ``course_titles``: code -> title, so a title can stand in for its code.
        """
        # Longest title first so a longer title wins over a shorter one inside it
        self.title_patterns: list[tuple[str, re.Pattern[str]]] = [
            (
                code,
                re.compile(
                    r"\b" + r"[\s-]+".join(map(re.escape, title.split())) + r"\b",
                    re.IGNORECASE,
                ),
            )
            for code, title in sorted((course_titles or {}).items(), key=lambda kv: -len(kv[1]))
        ]
        self.course_code_re = self.COURSE_CODE_RE
        if departments:
            known = "|".join(sorted(map(re.escape, departments)))
            self.course_code_re = re.compile(
                rf"\b(?:(?P<department>[A-Za-z]{{2,4}})-?|(?P<spaced>(?i:{known})) )"
                r"(?P<number>\d{3})\b"
            )

    def extract(self, raw_text: str) -> dict[str, Any]:
        """Extract all supported entities from ``raw_text`` and produce cleaned text.

        Returns a dictionary containing grouped entities, flat match metadata,
        raw text, cleaned text, and entity-masked text for downstream NLP stages.
        """
        text = raw_text or ""
        matches: list[ExtractedEntity] = []
        occupied_spans: list[tuple[int, int]] = []

        # Extract emails first so embedded numbers/tokens inside emails aren't re-matched
        emails: list[dict[str, Any]] = []
        for m in self.EMAIL_RE.finditer(text):
            span = m.span()
            occupied_spans.append(span)
            ent = ExtractedEntity(
                entity_type="email",
                value=m.group(0).lower(),
                raw_match=m.group(0),
                start=span[0],
                end=span[1],
                groups={
                    "local": m.group("local"),
                    "domain": m.group("domain").lower(),
                    "tld": m.group("tld").lower(),
                },
                pattern_name="EMAIL_RE",
            )
            matches.append(ent)
            emails.append(ent.to_dict())

        # Extract DD/MM/YYYY dates (and verify real calendar date)
        dates: list[dict[str, Any]] = []
        for m in self.DATE_RE.finditer(text):
            span = m.span()
            if self._overlaps(span, occupied_spans):
                continue
            day, month, year = m.group("day"), m.group("month"), m.group("year")
            if not self._is_valid_calendar_date(int(day), int(month), int(year)):
                continue
            occupied_spans.append(span)
            ent = ExtractedEntity(
                entity_type="date",
                value=f"{day}/{month}/{year}",
                raw_match=m.group(0),
                start=span[0],
                end=span[1],
                groups={"day": day, "month": month, "year": year},
                pattern_name="DATE_RE",
            )
            matches.append(ent)
            dates.append(ent.to_dict())

        # Extract 7-digit student IDs
        student_ids: list[dict[str, Any]] = []
        for m in self.STUDENT_ID_RE.finditer(text):
            span = m.span()
            if self._overlaps(span, occupied_spans):
                continue
            occupied_spans.append(span)
            ent = ExtractedEntity(
                entity_type="student_id",
                value=m.group("student_id"),
                raw_match=m.group(0),
                start=span[0],
                end=span[1],
                groups={"student_id": m.group("student_id")},
                pattern_name="STUDENT_ID_RE",
            )
            matches.append(ent)
            student_ids.append(ent.to_dict())

        # Extract course codes (e.g., CS101, NLP302, BAS114)
        course_codes: list[dict[str, Any]] = []
        for m in self.course_code_re.finditer(text):
            span = m.span()
            if self._overlaps(span, occupied_spans):
                continue
            dept = (m.group("department") or m.group("spaced")).upper()
            number = m.group("number")
            normalized_code = f"{dept}{number}"
            occupied_spans.append(span)
            ent = ExtractedEntity(
                entity_type="course_code",
                value=normalized_code,
                raw_match=m.group(0),
                start=span[0],
                end=span[1],
                groups={"department": dept, "number": number},
                pattern_name="COURSE_CODE_RE",
            )
            matches.append(ent)
            course_codes.append(ent.to_dict())

        matches.sort(key=lambda item: item.start)
        cleaned_text = self._build_cleaned_text(text, matches)
        masked_text = self._build_masked_text(text, matches)

        return {
            "raw_text": text,
            "cleaned_text": cleaned_text,
            "masked_text": masked_text,
            "entities": {
                "course_codes": course_codes,
                "student_ids": student_ids,
                "emails": emails,
                "dates": dates,
            },
            "matches": [m.to_dict() for m in matches],
            "entity_count": len(matches),
        }

    def replace_course_titles(
        self, text: str, mentioned_codes: set[str]
    ) -> tuple[str, list[dict[str, Any]]]:
        """Rewrite course titles in ``text`` to their codes.

        A title whose code is already mentioned ("BAS102 calculus") is left as is.
        Returns the new text and one course_code entity per replaced title.
        """
        found: list[dict[str, Any]] = []
        for code, pattern in self.title_patterns:
            if code in mentioned_codes:
                continue
            match = pattern.search(text)
            if not match:
                continue
            dept, number = re.match(r"([A-Z]+)(\d+)", code).groups()
            found.append(
                ExtractedEntity(
                    entity_type="course_code",
                    value=code,
                    raw_match=match.group(0),
                    start=match.start(),
                    end=match.end(),
                    groups={"department": dept, "number": number},
                    pattern_name="COURSE_TITLE_RE",
                ).to_dict()
            )
            text = pattern.sub(code, text)
        return text, found

    def validate_strict(self, entity_type: str, candidate: str) -> dict[str, Any]:
        """Validate an entire string against a ^...$ anchored entity pattern."""
        value = (candidate or "").strip()
        pattern_map = {
            "course_code": self.COURSE_CODE_STRICT_RE,
            "student_id": self.STUDENT_ID_STRICT_RE,
            "email": self.EMAIL_STRICT_RE,
            "date": self.DATE_STRICT_RE,
        }
        pattern = pattern_map.get(entity_type)
        if pattern is None:
            raise ValueError(f"Unsupported entity_type: {entity_type}")
        match = pattern.match(value)
        if not match:
            return {"valid": False, "groups": {}}
        if entity_type == "date":
            d, m, y = int(match.group("day")), int(match.group("month")), int(match.group("year"))
            if not self._is_valid_calendar_date(d, m, y):
                return {"valid": False, "groups": {}}
        return {"valid": True, "groups": match.groupdict()}

    @staticmethod
    def _overlaps(span: tuple[int, int], occupied: list[tuple[int, int]]) -> bool:
        return any(not (span[1] <= s or span[0] >= e) for s, e in occupied)

    @staticmethod
    def _is_valid_calendar_date(day: int, month: int, year: int) -> bool:
        try:
            datetime(year, month, day)
            return True
        except ValueError:
            return False

    def _build_cleaned_text(self, text: str, matches: list[ExtractedEntity]) -> str:
        """Canonicalize matched course codes/emails while stripping extra whitespace."""
        if not matches:
            return self.MULTISPACE_RE.sub(" ", text).strip()

        parts: list[str] = []
        cursor = 0
        for ent in matches:
            parts.append(text[cursor:ent.start])
            # Preserve course code in canonical uppercase (e.g. cs-101 -> CS101)
            parts.append(ent.value)
            cursor = ent.end
        parts.append(text[cursor:])
        rebuilt = "".join(parts)
        return self.MULTISPACE_RE.sub(" ", rebuilt).strip()

    def _build_masked_text(self, text: str, matches: list[ExtractedEntity]) -> str:
        """Replace structured entities with protected placeholders for downstream NLP."""
        if not matches:
            return self.MULTISPACE_RE.sub(" ", text).strip()

        placeholder_map = {
            "course_code": "ENTCOURSE",
            "student_id": "ENTSTUDENTID",
            "email": "ENTEMAIL",
            "date": "ENTDATE",
        }
        parts: list[str] = []
        cursor = 0
        for ent in matches:
            parts.append(text[cursor:ent.start])
            parts.append(placeholder_map[ent.entity_type])
            cursor = ent.end
        parts.append(text[cursor:])
        rebuilt = "".join(parts)
        return self.MULTISPACE_RE.sub(" ", rebuilt).strip()
