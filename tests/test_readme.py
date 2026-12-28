"""Consistency checks for the README results table against results/study.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = json.loads((ROOT / "results" / "study.json").read_text(encoding="utf-8"))
README = (ROOT / "README.md").read_text(encoding="utf-8")

TEMPERATURE_ROWS = (("-10 C", "-10C"), ("0 C", "0C"), ("25 C", "25C"))
GAUGE_ROWS = (("Textbook", "textbook"), ("Cautious", "cautious"))


def _points(value: float) -> str:
    return f"{value * 100:.1f}"


def _share(value: float) -> str:
    return f"{value * 100:.1f}%"


def test_readme_length_and_no_em_dash() -> None:
    assert len(README.splitlines()) <= 130
    assert "\u2014" not in README


def test_readme_table_matches_study_json() -> None:
    match = re.search(r"<!-- table-start -->(.*?)<!-- table-end -->", README, re.DOTALL)
    assert match is not None
    rows = {}
    for line in match.group(1).strip().splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if not cells or set(cells[0]) <= {"-", ":"} or cells[0] == "Temperature":
            continue
        rows[(cells[0], cells[1])] = cells[2:]

    for label, key in TEMPERATURE_ROWS:
        summary = STUDY["temperatures"][key]["summary"]["all_8"]
        for gauge_label, gauge in GAUGE_ROWS:
            entry = summary[gauge]
            median = entry["median"]
            worst = entry["worst"]
            expected = [
                _points(median["rms_after_30min"]),
                _points(worst["max_error_after_30min"]),
                _points(median["median_2sigma_width_after_30min"]),
                _share(median["coverage_2sigma_after_30min"]),
            ]
            assert rows[(label, gauge_label)] == expected


def test_readme_mentions_required_sections_and_links() -> None:
    for heading in (
        "## Why it happens",
        "## The fix and its price",
        "## Is it fair?",
        "## Run it",
        "## Limits",
        "## Data and references",
    ):
        assert heading in README
    assert "docs/img/claimed_vs_true.png" in README
    assert "docs/img/coverage.png" in README
    assert "https://kursat6155.github.io/battery-fuel-gauge/" in README
    assert "https://github.com/Kursat6155/battery-fuel-gauge" in README
    assert "https://eigenarium.com/en/sim/kalman-filter/" in README
    assert "Built with AI assistance (Claude and DeepSeek)." in README
    assert "doi:10.5683/SP3/ZVTR4B" in README
