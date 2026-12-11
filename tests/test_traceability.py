"""Every non-integer number in the report prose must trace to a value in results/**/*.csv.

Tables in report/bao_cao_full.md are generated from the CSVs, so only prose lines are scanned. A number
written with d decimals matches a CSV value v (or 100·v for percentages) when rounding v to d decimals
gives it. Numbers computed from several CSV values are listed in DERIVED with their formula.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SUPERSCRIPT = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
NUMBER = re.compile(r"(?<![\w.,/])(−?\d+(?:\.\d{3})*,\d+)(?:\s*·\s*10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)|e([−-]\d+))?(%?)")

# Numbers built from more than one CSV cell (ratios, differences, ranges of ratios): text -> formula.
DERIVED = {
    "156,7": "one tenth of gpu_function_seconds of matrix/a3-final-20261206-232708/full (gpu_runs.csv)",
    "0,0064": "k_round(E2 round-only dnll/mse) * (5.12 * mse_clip(pk) - (mse_round(P100) - mse_round(pk))), source_harm.csv",
    "13,0": "(mse_round(P100) - mse_round(pk)) / mse_clip(pk), krule-20261208 rows of source_harm.csv",
}


def _csv_values() -> np.ndarray:
    values = []
    for path in (ROOT / "results").rglob("*.csv"):
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle):
                for cell in row:
                    try:
                        values.append(float(cell))
                    except ValueError:
                        pass
    finite = np.abs(np.asarray(values, dtype=float))
    return np.unique(finite[np.isfinite(finite)])


def _prose_numbers(text: str):
    for line in text.splitlines():
        if line.lstrip().startswith(("|", "#", "[Nguồn")):
            continue
        for match in NUMBER.finditer(line):
            mantissa, power, exponent, percent = match.groups()
            digits = mantissa.replace("−", "").replace(".", "")
            decimals = len(digits.split(",")[1])
            value = float(digits.replace(",", "."))
            scale = int((power or "").translate(SUPERSCRIPT) or (exponent or "0").replace("−", "-"))
            yield match.group(0), value, decimals, scale, bool(percent)


def _traced(values: np.ndarray, value: float, decimals: int, scale: int, percent: bool) -> bool:
    """A percentage may be stored as a fraction (v) or already in percent (100·v)."""
    for factor in (0.01, 1.0) if percent else (1.0,):
        half = 0.5 * 10.0 ** (scale - decimals) * factor * (1 + 1e-9)
        target = value * 10.0**scale * factor
        lo, hi = np.searchsorted(values, [target - half, target + half])
        if hi > lo:
            return True
    return False


@pytest.fixture(scope="module")
def report() -> str:
    path = ROOT / "report/bao_cao_full.md"
    if not path.exists():
        pytest.skip("run scripts/render_report.py to write bao_cao_full.md")
    return path.read_text(encoding="utf-8")


def test_full_report_has_no_unfilled_table(report):
    assert "<!-- table:" not in report


def test_every_prose_number_traces_to_results(report):
    values = _csv_values()
    numbers = list(_prose_numbers(report))
    assert len(numbers) > 50  # the scanner still sees the prose
    untraced = sorted({text for text, *rest in numbers if text not in DERIVED and not _traced(values, *rest)})
    assert untraced == []


def test_derived_numbers_are_still_used(report):
    assert [key for key in DERIVED if key not in report] == []


def test_scanner_rejects_a_made_up_number():
    """Negative control: a fabricated precise number is caught (low-precision numbers can match by chance)."""
    values = _csv_values()
    [(text, *rest)] = list(_prose_numbers("MSE giảm 37,4182% và đạt 4,4441·10⁻⁵."))[:1]
    assert text == "37,4182%" and not _traced(values, *rest)
    hand = list(_prose_numbers("PPL 14,151 và CI [0,018; 0,028]"))
    assert [h[0] for h in hand] == ["14,151", "0,018", "0,028"]
    assert all(_traced(values, *h[1:]) for h in hand)
