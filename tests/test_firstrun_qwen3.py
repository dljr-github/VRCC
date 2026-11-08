"""The first-run wizard's opt-in Qwen3-ASR voice model: when the option is
offered, what ticking it changes in the plan, and what gets written."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from tests.test_firstrun_device_ui import _teardown, _wizard
from tests.test_firstrun_ui import _tick
from vrcc.core import hardware
from vrcc.download import manager
from vrcc.gui import firstrun_plan, firstrun_qwen3
from vrcc.stt.registry import WHISPER_MODELS
from vrcc.translate.registry import MT_MODELS

_GIB = 1024**3


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _qwen_wizard(tmp_path, monkeypatch, *, cuda=True, vram_gib=24, language="English"):
    monkeypatch.setattr(manager, "_cuda_eligible", lambda: cuda)
    monkeypatch.setattr(hardware, "can_run_cuda", lambda: cuda)
    monkeypatch.setattr(hardware, "total_vram_bytes", lambda index=0: vram_gib * _GIB)
    wiz, store, dm, bridge = _wizard(
        tmp_path, monkeypatch, tier="gpu_high", default_choice="gpu"
    )
    _tick(wiz, language, only=True)
    return wiz, store, dm, bridge


def test_hidden_without_a_usable_card(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch, cuda=False)
    try:
        assert wiz._qwen3_check.isHidden()
        assert wiz._qwen3_note.isHidden()
        assert firstrun_qwen3.chosen(wiz) is None
    finally:
        _teardown(wiz, bridge)


def test_offered_and_unticked_by_default(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        assert not wiz._qwen3_check.isHidden()
        assert wiz._qwen3_check.isEnabled()
        assert not wiz._qwen3_check.isChecked()
        assert wiz.voice_model == wiz.recommended_whisper
        assert "Apache-2.0" in wiz._qwen3_note.text()
        size = WHISPER_MODELS["qwen3-asr-1.7b-q8"].size_mb
        assert f"{size / 1000:.1f} GB" in wiz._qwen3_note.text()
    finally:
        _teardown(wiz, bridge)


def test_disabled_with_a_reason_when_the_card_is_too_small(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch, vram_gib=8)
    try:
        assert not wiz._qwen3_check.isHidden()
        assert not wiz._qwen3_check.isEnabled()
        assert "graphics card" in wiz._qwen3_note.text()
    finally:
        _teardown(wiz, bridge)


def test_smaller_model_is_offered_where_only_it_fits(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch, vram_gib=12)
    try:
        assert wiz._qwen3_check.isEnabled()
        wiz._qwen3_check.setChecked(True)
        assert wiz.voice_model == "qwen3-asr-0.6b-q8"
    finally:
        _teardown(wiz, bridge)


def test_disabled_for_a_language_it_cannot_transcribe(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        _tick(wiz, "English", "Spanish", only=True)
        assert not wiz._qwen3_check.isEnabled()
        assert "Chinese, Japanese, Korean and English only" in wiz._qwen3_note.text()
    finally:
        _teardown(wiz, bridge)


def test_a_tick_is_cleared_when_a_language_stops_being_served(
    qapp, tmp_path, monkeypatch
):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        wiz._qwen3_check.setChecked(True)
        _tick(wiz, "English", "Spanish", only=True)
        assert not wiz._qwen3_check.isChecked()
        assert wiz.voice_model == wiz.recommended_whisper
        _tick(wiz, "English", only=True)
        assert not wiz._qwen3_check.isChecked()
    finally:
        _teardown(wiz, bridge)


def test_ticking_swaps_the_voice_model_and_the_download_total(
    qapp, tmp_path, monkeypatch
):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        before = firstrun_plan.pending_mb(wiz)
        recommended = wiz.recommended_whisper
        mt_before = wiz.recommended_mt
        wiz._qwen3_check.setChecked(True)
        spec = WHISPER_MODELS["qwen3-asr-1.7b-q8"]
        assert wiz.voice_model == spec.id
        assert spec.label in wiz._summary_label.text()
        mt_mb = MT_MODELS[wiz.recommended_mt].size_mb
        assert firstrun_plan.pending_mb(wiz) == (
            spec.size_mb + firstrun_qwen3.server_mb() + mt_mb
        )
        assert wiz.recommended_whisper == recommended
        assert wiz.recommended_mt == mt_before
        wiz._qwen3_check.setChecked(False)
        assert wiz.voice_model == recommended
        assert firstrun_plan.pending_mb(wiz) == before
    finally:
        _teardown(wiz, bridge)


def test_ticking_downloads_and_writes_the_qwen3_model(qapp, tmp_path, monkeypatch):
    wiz, store, dm, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        recommended = wiz.recommended_whisper
        wiz._qwen3_check.setChecked(True)
        wiz._apply_recommendation()
        wiz._download_body()
        assert store.config.stt.model == "qwen3-asr-1.7b-q8"
        assert "qwen3-asr-1.7b-q8" in dm.downloaded
        assert recommended not in dm.downloaded
        assert store.config.translate.model == wiz.recommended_mt
    finally:
        _teardown(wiz, bridge)


def test_unticked_writes_the_recommendation(qapp, tmp_path, monkeypatch):
    wiz, store, dm, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        wiz._apply_recommendation()
        wiz._download_body()
        assert store.config.stt.model == wiz.recommended_whisper
        assert "qwen3-asr-1.7b-q8" not in dm.downloaded
    finally:
        _teardown(wiz, bridge)


def test_the_wizard_never_offers_the_llama_translation_model(
    qapp, tmp_path, monkeypatch
):
    wiz, store, dm, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        wiz._qwen3_check.setChecked(True)
        wiz._apply_recommendation()
        wiz._download_body()
        assert not MT_MODELS[wiz.recommended_mt].uses_llama_server
        assert not MT_MODELS[store.config.translate.model].uses_llama_server
        assert not any(
            MT_MODELS[m].uses_llama_server for m in dm.downloaded if m in MT_MODELS
        )
    finally:
        _teardown(wiz, bridge)


def test_the_option_is_frozen_while_a_download_runs(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        wiz._qwen3_check.setChecked(True)
        wiz._set_buttons_enabled(False)
        assert not wiz._qwen3_check.isEnabled()
        assert wiz.voice_model == "qwen3-asr-1.7b-q8"
        wiz._set_buttons_enabled(True)
        assert wiz._qwen3_check.isEnabled()
        assert wiz._qwen3_check.isChecked()
    finally:
        _teardown(wiz, bridge)
