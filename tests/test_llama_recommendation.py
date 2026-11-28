"""Which machines are steered to Qwen3-ASR and HY-MT, and which are left alone."""

from __future__ import annotations

import pytest

from vrcc.core import hardware
from vrcc.core.bench_tables import LLAMA_MT_VRAM_MB, LLAMA_STT_VRAM_MB
from vrcc.gui import model_fit
from vrcc.gui.model_fit import (
    HY_MT, QWEN3_LARGE, QWEN3_SMALL, llama_recommendation, recommends_llama_engines,
)
from vrcc.stt.registry import WHISPER_MODELS
from vrcc.translate.registry import MT_MODELS


def test_ids_exist_in_registries():
    assert WHISPER_MODELS[QWEN3_LARGE].uses_llama_server
    assert WHISPER_MODELS[QWEN3_SMALL].uses_llama_server
    assert MT_MODELS[HY_MT].uses_llama_server
    assert HY_MT in LLAMA_MT_VRAM_MB and QWEN3_LARGE in LLAMA_STT_VRAM_MB


@pytest.mark.parametrize("total_mb, voice, mt", [
    (32607, QWEN3_LARGE, HY_MT),
    (16384, QWEN3_LARGE, HY_MT),
    (13800, QWEN3_LARGE, HY_MT),
    (13000, QWEN3_SMALL, HY_MT),
    (12288, QWEN3_LARGE, None),
    (11000, QWEN3_SMALL, None),
    (10240, None, HY_MT),
    (8192, None, None),
    (6144, None, None),
])
def test_tiers_by_card_size(total_mb, voice, mt):
    rec = llama_recommendation(True, total_mb)
    assert (rec.voice, rec.translate) == (voice, mt)
    assert bool(rec.reason) == bool(voice or mt)


@pytest.mark.parametrize("eligible, total", [(False, 32607), (True, None), (True, 0)])
def test_ineligible_or_unknown_is_silent(eligible, total):
    rec = llama_recommendation(eligible, total)
    assert (rec.voice, rec.translate, rec.reason) == (None, None, "")


def test_cpu_device_is_silent_without_probing():
    def boom():
        raise AssertionError("probed")

    assert recommends_llama_engines("cpu", cuda_probe=boom).reason == ""


def test_uses_downloader_rule_by_default(monkeypatch):
    from vrcc.download import manager

    monkeypatch.setattr(manager, "_cuda_eligible", lambda: False)
    monkeypatch.setattr(hardware, "total_vram_bytes", lambda i=0: 32 * 1024**3)
    assert recommends_llama_engines().reason == ""
    monkeypatch.setattr(manager, "_cuda_eligible", lambda: True)
    rec = recommends_llama_engines()
    assert (rec.voice, rec.translate) == (QWEN3_LARGE, HY_MT)


def test_unknown_vram_is_silent(monkeypatch):
    monkeypatch.setattr(hardware, "total_vram_bytes", lambda i=0: None)
    assert recommends_llama_engines(cuda_probe=lambda: True).reason == ""


def test_reason_has_no_dash_or_jargon():
    for mb in (32607, 12288, 10240):
        text = llama_recommendation(True, mb).reason
        assert not any(c in text for c in "\u2014\u2013\u2015")
        assert "VRAM" not in text and "GPU" not in text


def test_hy_mt_row_feeds_fit_warning(monkeypatch):
    monkeypatch.setattr(hardware, "total_vram_bytes", lambda i=0: 9 * 1024**3)
    assert model_fit.vram_warning(1081, "cuda", HY_MT) is not None
    monkeypatch.setattr(hardware, "total_vram_bytes", lambda i=0: 16 * 1024**3)
    assert model_fit.vram_warning(1081, "cuda", HY_MT) is None
