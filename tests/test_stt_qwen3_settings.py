"""Settings with Qwen3-ASR as the voice model: the llama-server row, the
decoder-bound controls and the language greying."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QLabel

from tests.test_app_main_window import qapp  # noqa: F401
from vrcc.core.config import ConfigStore, default_paths
from vrcc.gui.settings import SettingsDialog

QWEN = "qwen3-asr-1.7b-q8"


def _dialog(tmp_path, **values):
    store = ConfigStore(default_paths(portable=True, app_dir=tmp_path).config_file)
    for key, value in values.items():
        section, field = key.split("__")
        setattr(getattr(store.config, section), field, value)
    return SettingsDialog(store)


def _server_label(dlg):
    (label,) = [w for w in dlg.findChildren(QLabel) if w.text() == "llama-server"]
    return label


@pytest.mark.parametrize(
    "voice, translate, shown",
    [
        (QWEN, "nllb-600M-int8", True),
        ("small", "hy-mt1.5-1.8b-q4", True),
        ("small", "nllb-600M-int8", False),
    ],
)
def test_server_row_follows_either_llama_model(qapp, tmp_path, voice, translate, shown):  # noqa: F811
    dlg = _dialog(tmp_path, stt__model=voice, translate__model=translate)
    try:
        assert (not _server_label(dlg).isHidden()) is shown
    finally:
        dlg.close()
        dlg.deleteLater()


def test_picking_qwen_shows_the_row_and_locks_the_beam_mode(qapp, tmp_path):  # noqa: F811
    dlg = _dialog(tmp_path, stt__model="small", translate__model="nllb-600M-int8")
    try:
        assert _server_label(dlg).isHidden() and dlg._mode.isEnabled()
        dlg._model_combo.setCurrentIndex(dlg._model_combo.findData(QWEN))
        assert not _server_label(dlg).isHidden()
        assert not dlg._mode.isEnabled()
    finally:
        dlg.close()
        dlg.deleteLater()


def test_language_bias_controls_stay_off_for_qwen(qapp, tmp_path):  # noqa: F811
    dlg = _dialog(tmp_path, stt__model=QWEN, stt__source_language="auto")
    try:
        assert not dlg._language_bias_combo.isEnabled()
    finally:
        dlg.close()
        dlg.deleteLater()
