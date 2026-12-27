"""Parse and compare numeric answers with units, percentages, signs and scale words."""

import re
from dataclasses import dataclass

RELATIVE_TOLERANCE = 0.005
# FinQA stores computed values to five decimals.
ABSOLUTE_TOLERANCE = 5e-6
# A rounded answer such as "8%" for 7.721% is accepted if rounding explains the gap
# and the gap is at most this share of the gold value.
ROUNDING_LIMIT = 0.05

_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_NUMBER = re.compile(
    r"(?<![\w.])(?P<sign>-\s?)?(?P<digits>\d+(?:\.\d+)?|\.\d+)"
    r"\s*(?:(?P<percent>%|percent\b)|(?P<scale>thousand|million|billion|trillion)\b)?"
)


@dataclass(frozen=True)
class Number:
    value: float  # as written, before any percent or scale word
    decimals: int
    percent: bool = False
    scale: float = 1.0


def parse_number(text: str) -> Number | None:
    """The single number in the text; None if there is none, or more than one."""
    text = text.lower().replace("\u2212", "-").replace("\\n", " ").strip().rstrip(".")
    text = re.sub(r"[$€£]\s*", "", text)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    if accounting := re.fullmatch(r"\(([\d.]+)\)(\s*%)?", text):
        text = f"-{accounting[1]}{accounting[2] or ''}"
    matches = list(_NUMBER.finditer(re.sub(r"\([^)]*\)", " ", text)))
    if len(matches) != 1:
        return None
    m = matches[0]
    value = float(m["digits"]) * (-1 if m["sign"] else 1)
    decimals = len(m["digits"].partition(".")[2])
    return Number(value, decimals, bool(m["percent"]), _SCALES.get(m["scale"] or "", 1.0))


def _multipliers(number: Number, percent_question: bool) -> set[float]:
    """Factors turning the written number into the values it may stand for."""
    if number.percent:
        return {0.01}
    factors = {1.0}
    if percent_question:
        factors.add(0.01)  # "12.6" for "what percentage ...?"
    if number.scale != 1.0:
        # Tables are often "in millions", so "9.1 billion" may be stored as 9100.
        factors |= {number.scale / unit for unit in (1.0, 1e3, 1e6, 1e9)}
    return factors


def _close(value: float, half_unit: float, gold: float, tolerance: float) -> bool:
    gap = abs(value - gold)
    if gap <= max(tolerance * abs(gold), ABSOLUTE_TOLERANCE):
        return True
    return gap <= min(half_unit * (1 + 1e-9), ROUNDING_LIMIT * abs(gold))


def numbers_match(
    answer: Number,
    gold: Number,
    percent_question: bool = False,
    tolerance: float = RELATIVE_TOLERANCE,
) -> bool:
    half_unit = 0.5 * 10**-answer.decimals
    return any(
        _close(answer.value * a, half_unit * a, gold.value * g, tolerance)
        for a in _multipliers(answer, percent_question)
        for g in _multipliers(gold, percent_question=False)
    )
