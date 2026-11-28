"""The first-run wizard's "Recommended for your PC" choice: Qwen3-ASR plus HY-MT1.5
pre-selected where an NVIDIA card can run them, absent and quiet where not,
with the backups the runtime fallback needs fetched beside them."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from tests.test_firstrun_device_ui import _teardown
from tests.test_firstrun_qwen3 import _qwen_wizard, qapp  # noqa: F401
from vrcc.core import engine_fallback
from vrcc.gui import firstrun_option
from vrcc.gui import firstrun_hymt, firstrun_plan, firstrun_qwen3
from vrcc.stt.registry import WHISPER_MODELS
from vrcc.translate.registry import MT_MODELS


@pytest.fixture(autouse=True)
def _unrestricted_locale(monkeypatch):
    monkeypatch.setattr(firstrun_hymt, "licence_restricted", lambda: False)


def test_a_capable_machine_gets_both_models_preselected(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        assert not wiz._accurate_check.isHidden()
        assert wiz._accurate_check.isChecked()
        assert wiz.voice_model == "qwen3-asr-1.7b-q8"
        assert wiz.mt_model == firstrun_hymt.MODEL_ID
        assert "Qwen3-ASR" in wiz._accurate_note.text()
        assert "HY-MT1.5" in wiz._accurate_note.text()
        assert wiz._advanced_box.isHidden()
    finally:
        _teardown(wiz, bridge)


def test_the_user_can_untick_the_recommendation(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        wiz._accurate_check.click()
        assert not wiz._accurate_check.isChecked()
        assert wiz.voice_model == wiz.recommended_whisper
        assert wiz.mt_model == wiz.recommended_mt
        assert firstrun_plan.backup_voice(wiz) is None
        assert firstrun_plan.backup_mt(wiz) is None
        wiz._accurate_check.click()
        assert wiz.voice_model == "qwen3-asr-1.7b-q8"
        assert wiz.mt_model == firstrun_hymt.MODEL_ID
    finally:
        _teardown(wiz, bridge)


def test_either_model_can_be_chosen_on_its_own(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        wiz._hymt_check.click()
        assert wiz.voice_model == "qwen3-asr-1.7b-q8"
        assert wiz.mt_model == wiz.recommended_mt
        assert not wiz._accurate_check.isChecked()
        wiz._hymt_check.click()
        assert wiz._accurate_check.isChecked()
    finally:
        _teardown(wiz, bridge)


def test_cpu_only_machine_keeps_the_proven_defaults_quietly(
    qapp, tmp_path, monkeypatch
):
    wiz, store, dm, bridge = _qwen_wizard(
        tmp_path, monkeypatch, cuda=False, vram_gib=8, choice="cpu", tier="cpu"
    )
    try:
        assert not wiz._device_choice._buttons["GPU"].isEnabled()
        assert "No graphics card" in wiz._device_choice._buttons["GPU"].toolTip()
        for widget in (
            wiz._accurate_check, wiz._accurate_note, wiz._advanced_btn,
            wiz._qwen3_check, wiz._hymt_check,
        ):
            assert widget.isHidden()
        assert wiz.voice_model == wiz.recommended_whisper
        assert wiz.mt_model == wiz.recommended_mt
        expected = (
            WHISPER_MODELS[wiz.recommended_whisper].size_mb
            + MT_MODELS[wiz.recommended_mt].size_mb
        )
        assert firstrun_plan.pending_mb(wiz) == expected
        wiz._apply_recommendation()
        wiz._download_body()
        assert store.config.stt.model == wiz.recommended_whisper
        assert store.config.translate.model == wiz.recommended_mt
        assert dm.downloaded == {wiz.recommended_whisper, wiz.recommended_mt}
        assert "graphics card" not in wiz._summary_label.text().replace(
            "no graphics card", ""
        )
    finally:
        _teardown(wiz, bridge)


def test_a_16_gb_card_walk_downloads_the_pair_and_the_backups(
    qapp, tmp_path, monkeypatch
):
    wiz, store, dm, bridge = _qwen_wizard(
        tmp_path, monkeypatch, vram_gib=16, tier="gpu_high"
    )
    try:
        assert wiz._accurate_check.isChecked()
        assert wiz.voice_model == "qwen3-asr-1.7b-q8"
        assert wiz.mt_model == firstrun_hymt.MODEL_ID
        wiz._apply_recommendation()
        wiz._download_body()
        assert store.config.stt.model == "qwen3-asr-1.7b-q8"
        assert store.config.translate.model == firstrun_hymt.MODEL_ID
        assert {
            firstrun_plan.backup_voice(wiz), firstrun_plan.backup_mt(wiz),
            "qwen3-asr-1.7b-q8", firstrun_hymt.MODEL_ID,
        } <= dm.downloaded
    finally:
        _teardown(wiz, bridge)


def test_a_12_gb_card_gets_only_the_voice_model(qapp, tmp_path, monkeypatch):
    # The two models do not both fit beside the VRChat reserve at 12 GB, so
    # the recommendation is the larger voice model alone.
    wiz, store, dm, bridge = _qwen_wizard(
        tmp_path, monkeypatch, vram_gib=12, tier="gpu_low"
    )
    try:
        assert wiz._accurate_check.isChecked()
        assert wiz.voice_model == "qwen3-asr-1.7b-q8"
        assert wiz._hymt_check.isHidden()
        assert wiz.mt_model == wiz.recommended_mt
        assert firstrun_plan.backup_mt(wiz) is None
        wiz._apply_recommendation()
        wiz._download_body()
        assert store.config.stt.model == "qwen3-asr-1.7b-q8"
        assert store.config.translate.model == wiz.recommended_mt
        assert firstrun_plan.backup_voice(wiz) in dm.downloaded
    finally:
        _teardown(wiz, bridge)


def test_a_10_gb_card_gets_only_the_translator(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(
        tmp_path, monkeypatch, vram_gib=10, tier="gpu_low"
    )
    try:
        assert wiz._qwen3_check.isHidden()
        assert wiz.voice_model == wiz.recommended_whisper
        assert wiz.mt_model == firstrun_hymt.MODEL_ID
        assert "HY-MT1.5" in wiz._accurate_note.text()
        assert "Qwen3" not in wiz._accurate_note.text()
    finally:
        _teardown(wiz, bridge)


def test_the_wizard_follows_the_measured_recommendation(qapp, tmp_path, monkeypatch):
    for gib in (8, 10, 12, 13, 16, 24):
        wiz, _s, _d, bridge = _qwen_wizard(
            tmp_path, monkeypatch, vram_gib=gib,
            tier="gpu_high" if gib >= 16 else "gpu_low",
        )
        try:
            rec = firstrun_option.recommendation(wiz)
            assert (wiz.voice_model == rec.voice) or rec.voice is None
            assert (wiz.mt_model == rec.translate) or rec.translate is None
        finally:
            _teardown(wiz, bridge)


def test_the_server_is_counted_once(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        voice, mt = WHISPER_MODELS["qwen3-asr-1.7b-q8"], MT_MODELS[firstrun_hymt.MODEL_ID]
        backups = (
            WHISPER_MODELS[firstrun_plan.backup_voice(wiz)].size_mb
            + MT_MODELS[firstrun_plan.backup_mt(wiz)].size_mb
        )
        assert firstrun_plan.pending_mb(wiz) == (
            voice.size_mb + mt.size_mb + backups + firstrun_qwen3.server_mb()
        )
        assert "backup" in wiz._summary_label.text().lower()
    finally:
        _teardown(wiz, bridge)


def test_a_target_hy_mt_cannot_write_leaves_it_out(qapp, tmp_path, monkeypatch):
    from vrcc.translate.llm_prompts import HY_MT_LANGUAGES

    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        combo = wiz._target_combo
        outside = [
            combo.itemText(i) for i in range(combo.count())
            if combo.itemText(i) not in HY_MT_LANGUAGES
        ]
        if not outside:
            pytest.skip("HY-MT writes every target")
        wiz._set_combo_text(combo, outside[0])
        assert not wiz._hymt_check.isEnabled()
        assert not wiz._hymt_check.isChecked()
        assert wiz.mt_model == wiz.recommended_mt
        assert outside[0] in wiz._hymt_note.text()
    finally:
        _teardown(wiz, bridge)


def test_translation_off_drops_hy_mt_from_the_plan(qapp, tmp_path, monkeypatch):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        wiz._translate_check.setChecked(False)
        assert wiz._hymt_check.isHidden()
        assert wiz.mt_model == wiz.recommended_mt
        assert firstrun_plan.backup_mt(wiz) is None
        assert firstrun_plan.pending_mb(wiz) == (
            WHISPER_MODELS["qwen3-asr-1.7b-q8"].size_mb
            + WHISPER_MODELS[firstrun_plan.backup_voice(wiz)].size_mb
            + firstrun_qwen3.server_mb()
        )
        wiz._translate_check.setChecked(True)
        assert wiz.mt_model == firstrun_hymt.MODEL_ID
    finally:
        _teardown(wiz, bridge)


def test_the_licence_territories_are_named_whenever_hy_mt_is_planned(
    qapp, tmp_path, monkeypatch
):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        assert not wiz._license_note.isHidden()
        assert "European Union" in wiz._license_note.text()
        wiz._hymt_check.click()
        assert "European Union" not in wiz._license_note.text()
    finally:
        _teardown(wiz, bridge)


def test_hy_mt_is_not_preselected_where_its_licence_does_not_apply(
    qapp, tmp_path, monkeypatch
):
    monkeypatch.setattr(firstrun_hymt, "licence_restricted", lambda: True)
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        assert wiz._qwen3_check.isChecked()
        assert not wiz._hymt_check.isChecked()
        assert wiz._hymt_check.isEnabled()
        assert wiz._accurate_check.isChecked()
        assert wiz.mt_model == wiz.recommended_mt
        wiz._hymt_check.click()
        assert wiz.mt_model == firstrun_hymt.MODEL_ID
    finally:
        _teardown(wiz, bridge)


@pytest.mark.parametrize(
    "locale,expected",
    [("en_GB", True), ("de_DE", True), ("ko_KR", True), ("en_US", False), ("ja_JP", False)],
)
def test_licence_territories(monkeypatch, locale, expected):
    from PySide6.QtCore import QLocale

    monkeypatch.undo()
    monkeypatch.setattr(QLocale, "system", staticmethod(lambda: QLocale(locale)))
    assert firstrun_hymt.licence_restricted() is expected


def test_backups_are_what_the_runtime_fallback_finds(qapp, tmp_path, monkeypatch):
    for language in ("English", "Japanese"):
        wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch, language=language)
        try:
            models = tmp_path / language
            for kind, model_id in (
                ("whisper", firstrun_plan.backup_voice(wiz)),
                ("mt", firstrun_plan.backup_mt(wiz)),
            ):
                folder = models / kind / model_id
                folder.mkdir(parents=True)
                (folder / "model.bin").write_bytes(b"x")
            spec = MT_MODELS[firstrun_plan.backup_mt(wiz)]
            (models / "mt" / spec.id / spec.spm_file).write_bytes(b"x")
            assert engine_fallback.proven_stt_id(models) == firstrun_plan.backup_voice(wiz)
            assert engine_fallback.proven_mt_id(models) == spec.id
        finally:
            _teardown(wiz, bridge)


def test_the_summary_names_each_backup_and_its_size_in_plain_words(
    qapp, tmp_path, monkeypatch
):
    from vrcc.gui.model_labels import fmt_size

    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        text = "\n".join(firstrun_plan.summary_lines(wiz))
        voice = WHISPER_MODELS[firstrun_plan.backup_voice(wiz)]
        mt = MT_MODELS[firstrun_plan.backup_mt(wiz)]
        assert "Backup voice model" in text
        assert "Backup translation model" in text
        assert fmt_size(voice.size_mb) in text and fmt_size(mt.size_mb) in text
        assert "llama" not in text.lower()
    finally:
        _teardown(wiz, bridge)


def test_the_option_notes_call_the_server_a_helper_program(
    qapp, tmp_path, monkeypatch
):
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        for note in (wiz._qwen3_note, wiz._hymt_note):
            assert "helper program" in note.text()
            assert "llama" not in note.text().lower()
    finally:
        _teardown(wiz, bridge)
