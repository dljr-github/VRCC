"""The first-run wizard's Qwen3-ASR voice option: where it is offered, that it is
pre-selected where it can run, and what ticking it changes in the plan and in
what gets written."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from tests.test_firstrun_device_ui import _teardown, _wizard
from tests.test_firstrun_ui import _FakeDownloadManager, _tick
from vrcc.core import hardware, recommend
from vrcc.download import manager
from vrcc.gui import firstrun_languages, firstrun_plan, firstrun_qwen3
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


def _qwen_wizard(
    tmp_path, monkeypatch, *, cuda=True, vram_gib=24, language="English",
    choice="gpu", tier="gpu_high",
):
    monkeypatch.setattr(manager, "_cuda_eligible", lambda: cuda)
    monkeypatch.setattr(_FakeDownloadManager, "_cuda_probe", staticmethod(lambda: cuda))
    monkeypatch.setattr(hardware, "can_run_cuda", lambda: cuda)
    monkeypatch.setattr(hardware, "total_vram_bytes", lambda index=0: vram_gib * _GIB)
    # recommend binds these names at import, so patching hardware alone would
    # leave the proven half of the plan sized for the machine running the tests.
    monkeypatch.setattr(recommend, "can_run_cuda", lambda: cuda)
    monkeypatch.setattr(recommend, "total_vram_bytes", lambda index=0: vram_gib * _GIB)
    wiz, store, dm, bridge = _wizard(
        tmp_path, monkeypatch, tier=tier, default_choice=choice,
        device_count=1 if cuda else 0,
    )
    assert wiz._vram_mb == (vram_gib * 1024 if cuda else None)
    # _tick toggles off a set that is already exactly the one asked for, and
    # the wizard may have pre-ticked this language from the OS locale.
    if firstrun_languages.checked_spoken(wiz) != [language]:
        _tick(wiz, language, only=True)
    return wiz, store, dm, bridge


def test_hidden_without_a_usable_card(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch, cuda=False)
    try:
        assert wiz._qwen3_check.isHidden()
        assert wiz._qwen3_note.isHidden()
        assert wiz._accurate_check.isHidden()
        assert firstrun_qwen3.chosen(wiz) is None
    finally:
        _teardown(wiz, bridge)


def test_preselected_where_it_can_run(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        assert not wiz._qwen3_check.isHidden()
        assert wiz._qwen3_check.isEnabled()
        assert wiz._qwen3_check.isChecked()
        assert wiz.voice_model == "qwen3-asr-1.7b-q8"
        assert "Apache-2.0" in wiz._qwen3_note.text()
        size = WHISPER_MODELS["qwen3-asr-1.7b-q8"].size_mb
        assert f"{size / 1000:.1f} GB" in wiz._qwen3_note.text()
    finally:
        _teardown(wiz, bridge)


def test_a_card_too_small_is_left_quiet(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(
        tmp_path, monkeypatch, vram_gib=8, tier="gpu_low"
    )
    try:
        assert wiz._qwen3_check.isHidden()
        assert wiz._qwen3_note.isHidden()
        assert wiz.voice_model == wiz.recommended_whisper
        assert "graphics card" not in wiz._accurate_note.text() or wiz._accurate_note.isHidden()
    finally:
        _teardown(wiz, bridge)


def test_smaller_model_is_selected_where_only_it_fits_beside_hy_mt(
    qapp, tmp_path, monkeypatch
):
    wiz, _s, _d, bridge = _qwen_wizard(
        tmp_path, monkeypatch, vram_gib=13, tier="gpu_low"
    )
    try:
        assert wiz._qwen3_check.isEnabled()
        assert wiz._qwen3_check.isChecked()
        assert wiz.voice_model == "qwen3-asr-0.6b-q8"
    finally:
        _teardown(wiz, bridge)


def test_disabled_for_a_language_it_cannot_transcribe(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        _tick(wiz, "English", "Spanish", only=True)
        assert not wiz._qwen3_check.isEnabled()
        assert not wiz._qwen3_check.isChecked()
        assert "Chinese, Japanese, Korean and English only" in wiz._qwen3_note.text()
        assert wiz.voice_model == wiz.recommended_whisper
    finally:
        _teardown(wiz, bridge)


def test_the_default_returns_when_a_language_is_served_again(
    qapp, tmp_path, monkeypatch
):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        _tick(wiz, "English", "Spanish", only=True)
        assert not wiz._qwen3_check.isChecked()
        _tick(wiz, "English", only=True)
        assert wiz._qwen3_check.isChecked()
    finally:
        _teardown(wiz, bridge)


def test_a_user_decline_survives_a_language_change(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        wiz._qwen3_check.click()
        assert not wiz._qwen3_check.isChecked()
        _tick(wiz, "English", "Spanish", only=True)
        _tick(wiz, "English", only=True)
        assert not wiz._qwen3_check.isChecked()
        assert wiz.voice_model == wiz.recommended_whisper
    finally:
        _teardown(wiz, bridge)


def test_choosing_cpu_disables_and_unticks_it_with_a_tooltip(
    qapp, tmp_path, monkeypatch
):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        wiz._device_choice.set_value("CPU")
        assert wiz._qwen3_check.isHidden() is False
        assert not wiz._qwen3_check.isEnabled()
        assert not wiz._qwen3_check.isChecked()
        assert "Run on to GPU" in wiz._qwen3_check.toolTip()
        assert wiz.voice_model == wiz.recommended_whisper
        wiz._device_choice.set_value("GPU")
        assert wiz._qwen3_check.isChecked()
    finally:
        _teardown(wiz, bridge)


def test_the_cpu_plan_never_includes_the_cuda_server(qapp, tmp_path, monkeypatch):
    wiz, _s, dm, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        gpu_total = firstrun_plan.pending_mb(wiz)
        wiz._device_choice.set_value("CPU")
        cpu_total = firstrun_plan.pending_mb(wiz)
        assert cpu_total < gpu_total
        sizes = [WHISPER_MODELS[wiz.recommended_whisper].size_mb,
                 MT_MODELS[wiz.recommended_mt].size_mb]
        assert cpu_total == sum(sizes)
        wiz._apply_recommendation()
        wiz._download_body()
        assert not any(
            (WHISPER_MODELS.get(m) or MT_MODELS[m]).uses_llama_server
            for m in dm.downloaded
        )
    finally:
        _teardown(wiz, bridge)


def test_the_plan_adds_the_model_the_server_and_the_backups(
    qapp, tmp_path, monkeypatch
):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        wiz._hymt_check.click()
        spec = WHISPER_MODELS["qwen3-asr-1.7b-q8"]
        backup = WHISPER_MODELS[firstrun_plan.backup_voice(wiz)]
        mt = MT_MODELS[wiz.recommended_mt]
        assert wiz.mt_model == wiz.recommended_mt
        assert firstrun_plan.pending_mb(wiz) == (
            spec.size_mb + backup.size_mb + firstrun_qwen3.server_mb() + mt.size_mb
        )
        assert spec.label in wiz._summary_label.text()
        wiz._qwen3_check.click()
        assert wiz.voice_model == wiz.recommended_whisper
        assert firstrun_plan.backup_voice(wiz) is None
        assert firstrun_plan.pending_mb(wiz) == (
            WHISPER_MODELS[wiz.recommended_whisper].size_mb + mt.size_mb
        )
    finally:
        _teardown(wiz, bridge)


def test_it_downloads_and_writes_the_qwen3_model_and_its_backup(
    qapp, tmp_path, monkeypatch
):
    wiz, store, dm, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        backup = firstrun_plan.backup_voice(wiz)
        wiz._apply_recommendation()
        wiz._download_body()
        assert store.config.stt.model == "qwen3-asr-1.7b-q8"
        assert {"qwen3-asr-1.7b-q8", backup} <= dm.downloaded
    finally:
        _teardown(wiz, bridge)


def test_declined_writes_the_recommendation(qapp, tmp_path, monkeypatch):
    wiz, store, dm, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        wiz._qwen3_check.click()
        wiz._apply_recommendation()
        wiz._download_body()
        assert store.config.stt.model == wiz.recommended_whisper
        assert "qwen3-asr-1.7b-q8" not in dm.downloaded
    finally:
        _teardown(wiz, bridge)


def test_the_option_is_frozen_while_a_download_runs(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        wiz._set_buttons_enabled(False)
        assert not wiz._qwen3_check.isEnabled()
        assert not wiz._accurate_check.isEnabled()
        assert wiz.voice_model == "qwen3-asr-1.7b-q8"
        wiz._set_buttons_enabled(True)
        assert wiz._qwen3_check.isEnabled()
        assert wiz._qwen3_check.isChecked()
    finally:
        _teardown(wiz, bridge)
