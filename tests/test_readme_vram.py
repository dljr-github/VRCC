"""The VRAM thresholds the README states are the ones llama_recommendation
applies. The README rounds to a tenth of a binary gigabyte, so each edge is
checked a little inside either side of the stated figure."""

from __future__ import annotations

import re
from pathlib import Path

from vrcc.gui.model_fit import (
    HY_MT, QWEN3_LARGE, QWEN3_SMALL, llama_recommendation,
)

README = Path(__file__).resolve().parent.parent / "README.md"
_PICKS = {
    "Qwen3-ASR 1.7B and HY-MT1.5": (QWEN3_LARGE, HY_MT),
    "Qwen3-ASR 0.6B and HY-MT1.5": (QWEN3_SMALL, HY_MT),
    "Qwen3-ASR 1.7B, default translation": (QWEN3_LARGE, None),
    "Qwen3-ASR 0.6B, default translation": (QWEN3_SMALL, None),
    "HY-MT1.5, default speech model": (None, HY_MT),
    "The proven defaults, nothing else offered": (None, None),
}
_ROW = re.compile(
    r"^\| (?:Under )?(\d+\.\d) GB(?: or more| up to \d+\.\d GB)? \| (.+) \|$"
)


def _rows():
    rows = []
    for line in README.read_text(encoding="utf-8").splitlines():
        match = _ROW.match(line)
        if match and match.group(2) in _PICKS:
            rows.append((line, float(match.group(1)), _PICKS[match.group(2)]))
    return rows


def _pick(total_mb):
    rec = llama_recommendation(True, total_mb)
    return rec.voice, rec.translate


def test_the_readme_lists_every_tier():
    assert [pick for _, _, pick in _rows()] == list(_PICKS.values())


def test_each_readme_threshold_matches_the_code():
    rows = _rows()
    for index, (line, gb, pick) in enumerate(rows):
        edge_mb = round(gb * 1024)
        if line.startswith("| Under"):
            assert _pick(edge_mb - 128) == pick, line
            assert _pick(edge_mb + 64) != pick, line
            continue
        assert _pick(edge_mb + 64) == pick, line
        below = rows[index + 1][2]
        assert _pick(edge_mb - 128) == below, line
