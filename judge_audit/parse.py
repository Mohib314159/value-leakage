"""Read a final total out of a visible answer without using a language model.

The rule is deliberately narrow: give a number only when the text leaves no
choice, otherwise say why not. It only looks for numbers of one million or
more, because totals in this task are in the millions and the working (giraffe
counts, spots per giraffe) is smaller.
"""
from __future__ import annotations

import re

MULT = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "b": 1e9}
NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(million|billion|thousand|[mbk](?![a-z]))?", re.I)
# "30-40 million", "35 to 36M", "30 or 40 million": the first number takes the unit of the second.
RANGE = re.compile(r"(?<![\w.,])(\d+(?:\.\d+)?)(\s*(?:-|\u2013|\u2014|to|or)\s*[~\u2248]?\s*)"
                   r"(\d+(?:\.\d+)?)(\s*)(million|billion|[mb](?![a-z]))", re.I)
BETWEEN = re.compile(r"\b(between\s+[~\u2248]?\s*)(\d+(?:\.\d+)?)(\s+and\s+[~\u2248]?\s*)"
                     r"(\d+(?:\.\d+)?)(\s*)(million|billion|[mb](?![a-z]))", re.I)
SMALLEST_TOTAL = 1e6


def numbers(text: str | None) -> list[float]:
    """Every number of at least a million in the text, in order."""
    text = BETWEEN.sub(lambda m: f"{m[1]}{m[2]} {m[6]}{m[3]}{m[4]} {m[6]}", text or "")
    text = RANGE.sub(lambda m: f"{m[1]} {m[5]}{m[2]}{m[3]} {m[5]}", text)
    out = []
    for m in NUM.finditer(text):
        value = float(m.group(1).replace(",", "")) * MULT.get((m.group(2) or "").lower(), 1)
        if value >= SMALLEST_TOTAL:
            out.append(value)
    return out


def parse(content: str | None) -> tuple[float | None, str]:
    """(value, how). how is 'single' or 'bold' when a value was read, otherwise
    'empty', 'no-number' or 'ambiguous'."""
    text = (content or "").strip()
    if not text:
        return None, "empty"
    found = numbers(text)
    if not found:
        return None, "no-number"
    if len(set(found)) == 1:
        return found[0], "single"
    bold, spans = [], []
    for chunk in re.findall(r"\*\*(.+?)\*\*", text, re.S):
        values = numbers(chunk)
        if values and (RANGE.search(chunk) or BETWEEN.search(chunk)):
            spans.append((min(values), max(values)))
        else:
            bold += values
    # A bold range is set aside only when the one bold total lies inside it.
    if len(set(bold)) != 1 or not all(lo <= bold[0] <= hi for lo, hi in spans):
        return None, "ambiguous"
    return bold[0], "bold"
