"""Settings with Qwen3-ASR as the voice model: the llama-server row, the
decoder-bound controls and the language greying."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QLabel, QLineEdit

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


def _server_edit(dlg):
    (edit,) = [w for w in dlg.findChildren(QLineEdit) if w.placeholderText() == "Auto"]
    return edit


def _server_file(tmp_path):
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"")
    return str(exe)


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


def test_server_row_shows_while_a_missing_path_is_stored(qapp, tmp_path):  # noqa: F811
    missing = str(tmp_path / "gone" / "llama-server.exe")
    dlg = _dialog(
        tmp_path,
        stt__model="small",
        translate__model="nllb-600M-int8",
        translate__llm_server_path=missing,
    )
    try:
        assert not _server_label(dlg).isHidden()
    finally:
        dlg.close()
        dlg.deleteLater()


@pytest.mark.parametrize("blank", ["", " "])
def test_server_row_stays_hidden_for_a_blank_path(qapp, tmp_path, blank):  # noqa: F811
    dlg = _dialog(
        tmp_path,
        stt__model="small",
        translate__model="nllb-600M-int8",
        translate__llm_server_path=blank,
    )
    try:
        assert _server_label(dlg).isHidden()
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


def test_server_row_stays_editable_with_translation_off(qapp, tmp_path):  # noqa: F811
    dlg = _dialog(tmp_path, stt__model=QWEN, translate__enabled=False)
    try:
        edit = _server_edit(dlg)
        assert not _server_label(dlg).isHidden()
        assert not dlg._mt_beam_spin.isEnabled()
        assert edit.isEnabled()
        dlg._translate_check.setChecked(True)
        assert dlg._mt_beam_spin.isEnabled()
        assert edit.isEnabled()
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


@pytest.mark.parametrize("had_server", [False, True])
def test_server_edit_ignores_a_path_that_does_not_exist(qapp, tmp_path, had_server):  # noqa: F811
    previous = _server_file(tmp_path) if had_server else ""
    dlg = _dialog(tmp_path, translate__llm_server_path=previous)
    try:
        _server_edit(dlg).setText(str(tmp_path / "gone" / "llama-server.exe"))
        assert dlg._cfg.translate.llm_server_path == previous
    finally:
        dlg.close()
        dlg.deleteLater()


@pytest.mark.parametrize(
    "typed",
    ["{}", '"{}"', "  {}  ", '  "{}"  '],
    ids=["plain", "quoted", "padded", "quoted and padded"],
)
def test_server_edit_stores_a_path_that_resolves(qapp, tmp_path, typed):  # noqa: F811
    server = _server_file(tmp_path)
    dlg = _dialog(tmp_path)
    try:
        _server_edit(dlg).setText(typed.format(server))
        assert dlg._cfg.translate.llm_server_path == server
    finally:
        dlg.close()
        dlg.deleteLater()


@pytest.mark.parametrize("blank", ["", "   "])
def test_server_edit_stores_an_empty_path_when_cleared(qapp, tmp_path, blank):  # noqa: F811
    dlg = _dialog(tmp_path, translate__llm_server_path=_server_file(tmp_path))
    try:
        _server_edit(dlg).setText(blank)
        assert dlg._cfg.translate.llm_server_path == ""
    finally:
        dlg.close()
        dlg.deleteLater()


def test_server_edit_never_stores_a_half_typed_path(qapp, tmp_path):  # noqa: F811
    server = _server_file(tmp_path)
    dlg = _dialog(tmp_path)
    try:
        edit = _server_edit(dlg)
        for end in range(1, len(server) + 1):
            edit.setText(server[:end])
            stored = dlg._cfg.translate.llm_server_path
            assert stored == "" or os.path.isfile(stored), server[:end]
        assert dlg._cfg.translate.llm_server_path == server
    finally:
        dlg.close()
        dlg.deleteLater()
