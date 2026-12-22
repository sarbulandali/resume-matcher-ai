"""Resume skill extraction with safe token boundaries.

Taxonomy lives in data/taxonomy.json (canonical -> aliases), decoupled
from code. Aliases are matched longest-first with lookarounds instead of
\\b, because \\b fails for punctuation skills: C++, C#, .NET, Node.js.
Short tokens (Go, C, R, AI) therefore never match inside Google/React.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"
# A skill may not be glued to letters/digits/_/+/#/. on either side.
_LEFT = r"(?<![A-Za-z0-9_+#.])"
_RIGHT = r"(?![A-Za-z0-9_+#.])"


class ExtractionResult(BaseModel):
    canonical_skills: list[str] = Field(default_factory=list)
    matched_aliases: list[str] = Field(default_factory=list)


@lru_cache(maxsize=1)
def load_taxonomy(path: str | None = None) -> dict[str, list[str]]:
    p = Path(path) if path else TAXONOMY_PATH
    data = json.loads(p.read_text(encoding="utf-8"))
    return {str(k).lower(): [str(a).lower() for a in v] for k, v in data.items()}


@lru_cache(maxsize=1)
def _patterns() -> list[tuple[str, re.Pattern[str]]]:
    pairs: list[tuple[str, str]] = []
    for canonical, aliases in load_taxonomy().items():
        for alias in {canonical, *aliases}:
            pairs.append((canonical, alias))
    # Longest alias first so 'node.js' wins over 'node', 'asp.net' over '.net'.
    pairs.sort(key=lambda item: len(item[1]), reverse=True)
    return [
        (canonical, re.compile(_LEFT + re.escape(alias) + _RIGHT, re.IGNORECASE))
        for canonical, alias in pairs
    ]


def extract_skills(text: str) -> dict:
    """Return {'canonical_skills': [...], 'matched_aliases': [...]}, sorted unique."""
    if not text or not text.strip():
        return ExtractionResult().model_dump()
    found: list[tuple[int, int, str, str]] = []
    for canonical, pattern in _patterns():
        for match in pattern.finditer(text):
            found.append((match.start(), match.end(), canonical, match.group(0)))
    # Keep non-overlapping spans, preferring earlier then longer matches.
    found.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    canonical_set: set[str] = set()
    alias_set: set[str] = set()
    occupied_until = -1
    for start, end, canonical, raw in found:
        if start < occupied_until:
            continue
        occupied_until = end
        canonical_set.add(canonical)
        alias_set.add(raw)
    result = ExtractionResult(
        canonical_skills=sorted(canonical_set),
        matched_aliases=sorted(alias_set, key=str.lower),
    )
    return result.model_dump()


def normalize_skills(raw_skills: list[str]) -> list[str]:
    """Normalize a list of raw skill strings to sorted canonical skills."""
    canonical: set[str] = set()
    for raw in raw_skills or []:
        canonical.update(extract_skills(str(raw))["canonical_skills"])
    return sorted(canonical)
