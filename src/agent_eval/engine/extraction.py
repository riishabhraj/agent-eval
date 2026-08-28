"""Deterministic, regex-based slot extraction from user turns.

Why deterministic extraction instead of an LLM call: the whole point of AgentEval is
to be reproducible and to run offline. A regex/lexicon extractor is transparent (we
can enumerate exactly what it can and cannot understand) and free to run thousands of
times in an experiment. Its ceiling is much lower than an LLM's — it cannot handle
genuinely novel phrasing — but for the constrained slot set here (budget,
configuration, timeline) and three languages, a curated pattern set covers the
scenario dataset by construction, since the dataset is itself generated from a small
set of phrasing templates (see scenarios/generator.py).

Complexity: each `extract_turn` call is O(patterns) regex matches over one turn's
text (patterns is small, low tens) — negligible versus conversation length.

Limitation: this is a slot extractor, not a semantic parser. Sarcasm, negation
("not one crore, more like eighty lakh") and compositional phrasing outside the
curated patterns will not extract correctly. This is a documented, intentional
ceiling for the prototype (see docs/architecture.md limitations section).
"""

from __future__ import annotations

import re
from typing import Any

_NUMBER_WORDS: dict[str, int] = {
    # English
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    # Hinglish transliteration
    "ek": 1,
    "do": 2,
    "teen": 3,
    "char": 4,
    "chaar": 4,
    "paanch": 5,
    "panch": 5,
    "chhe": 6,
    "che": 6,
    "saat": 7,
    "aath": 8,
    "nau": 9,
    "das": 10,
    # Hindi (Devanagari)
    "एक": 1,
    "दो": 2,
    "तीन": 3,
    "चार": 4,
    "पांच": 5,
    "पाँच": 5,
    "छह": 6,
    "छः": 6,
    "सात": 7,
    "आठ": 8,
    "नौ": 9,
    "दस": 10,
}

_NUMBER_WORD_ALTERNATION = "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True))

# Python's \b is defined via \w transitions, and \w does not include Unicode
# combining marks (category Mn) — e.g. the nukta in ड़ (U+0921 + U+093C). That
# means \b silently inserts a false boundary *inside* Devanagari conjuncts like
# करोड़, causing a trailing \b to never match. We treat the whole Devanagari
# block as "word-like" instead, so boundaries work correctly for mixed EN/HI text.
_WORD_CLASS = r"[\wऀ-ॿ]"
_LB = rf"(?<!{_WORD_CLASS})"  # left boundary
_RB = rf"(?!{_WORD_CLASS})"  # right boundary

_CRORE_UNIT = r"crore|cr|करोड़"
_LAKH_UNIT = r"lakh|lac|लाख"

_BUDGET_PATTERNS: list[tuple[re.Pattern[str], float]] = [
    # digit + crore/lakh, e.g. "1.2 crore", "1.2 करोड़", "80 lakh"
    (re.compile(rf"(\d+(?:\.\d+)?)\s*(?:{_CRORE_UNIT}){_RB}", re.IGNORECASE), 1e7),
    (re.compile(rf"(\d+(?:\.\d+)?)\s*(?:{_LAKH_UNIT}){_RB}", re.IGNORECASE), 1e5),
    # word-number + crore/lakh, e.g. "a crore", "ek crore", "एक करोड़"
    (
        re.compile(
            rf"{_LB}({_NUMBER_WORD_ALTERNATION})\s*(?:{_CRORE_UNIT}){_RB}", re.IGNORECASE
        ),
        1e7,
    ),
    (
        re.compile(
            rf"{_LB}({_NUMBER_WORD_ALTERNATION})\s*(?:{_LAKH_UNIT}){_RB}", re.IGNORECASE
        ),
        1e5,
    ),
    # raw rupee figure, e.g. "₹1200000" — lowest priority, tried last
    (re.compile(r"₹\s*(\d{5,})"), 1.0),
]

_MONTH_UNIT = r"month|months|mahine|mahina|maheene|महीने|महीना|महीनों"

_TIMELINE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(rf"(\d+)\s*(?:{_MONTH_UNIT}){_RB}", re.IGNORECASE),
    re.compile(
        rf"{_LB}({_NUMBER_WORD_ALTERNATION})\s*(?:{_MONTH_UNIT}){_RB}", re.IGNORECASE
    ),
]

_CONFIG_RE = re.compile(r"(\d)\s*-?\s*bhk", re.IGNORECASE)


def _resolve_number(token: str) -> float:
    if token.replace(".", "", 1).isdigit():
        return float(token)
    return float(_NUMBER_WORDS[token.lower()])


def extract_budget(text: str) -> float | None:
    for pattern, multiplier in _BUDGET_PATTERNS:
        match = pattern.search(text)
        if match:
            return _resolve_number(match.group(1)) * multiplier
    return None


def extract_configuration(text: str) -> str | None:
    match = _CONFIG_RE.search(text)
    if match:
        return f"{match.group(1)}BHK"
    return None


def extract_timeline_months(text: str) -> int | None:
    for pattern in _TIMELINE_PATTERNS:
        match = pattern.search(text)
        if match:
            return int(_resolve_number(match.group(1)))
    return None


class FactExtractor:
    """Extracts the fixed slot set (budget, configuration, timeline_months) from a
    single turn of text. Returns only the fields it found — callers fold partial
    results over a conversation (see engine.state.StateReconstructor)."""

    def extract_turn(self, text: str) -> dict[str, Any]:
        facts: dict[str, Any] = {}
        budget = extract_budget(text)
        if budget is not None:
            facts["budget"] = budget
        configuration = extract_configuration(text)
        if configuration is not None:
            facts["configuration"] = configuration
        timeline = extract_timeline_months(text)
        if timeline is not None:
            facts["timeline_months"] = timeline
        return facts
