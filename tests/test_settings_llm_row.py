"""The llama-server path row: error status for a bad path, accessible names."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QPushButton

from tests.test_app_main_window import qapp  # noqa: F401
from tests.test_stt_qwen3_settings import _dialog, _server_edit, _server_file

ADVICE = "Download the model in the Models window"


def _status(dlg):
    return next(
        w for w in dlg.findChildren(QLabel)
        if w.text().startswith(("Using", "No file", "Not found"))
    )


def _close(dlg):
    dlg.close()
    dlg.deleteLater()


def test_a_bad_path_is_an_error_not_download_advice(qapp, tmp_path):  # noqa: F811
    dlg = _dialog(tmp_path, translate__model="hy-mt1.5-1.8b-q4")
    try:
        _server_edit(dlg).setText(str(tmp_path / "gone" / "llama-server.exe"))
        status = _status(dlg)
        for _ in range(40):
            if status.text().startswith("No file at that path"):
                break
            QTest.qWait(100)
        assert status.text().startswith("No file at that path")
        assert ADVICE not in status.text()
        assert status.styleSheet() == dlg._warn_style
    finally:
        _close(dlg)


def test_an_empty_field_keeps_the_download_advice(qapp, tmp_path, monkeypatch):  # noqa: F811
    from vrcc.translate import llm_proc

    monkeypatch.setattr(llm_proc, "find_servers", lambda *_a: [])
    dlg = _dialog(tmp_path, translate__model="hy-mt1.5-1.8b-q4")
    try:
        _server_edit(dlg).setText("")
        QTest.qWait(400)
        status = _status(dlg)
        assert ADVICE in status.text()
        assert status.styleSheet() == dlg._muted_style
    finally:
        _close(dlg)


def test_a_good_path_reads_as_using_it_and_clears_the_error(qapp, tmp_path):  # noqa: F811
    dlg = _dialog(tmp_path, translate__model="hy-mt1.5-1.8b-q4")
    try:
        edit = _server_edit(dlg)
        edit.setText(str(tmp_path / "gone.exe"))
        QTest.qWait(400)
        edit.setText(_server_file(tmp_path))
        QTest.qWait(400)
        status = _status(dlg)
        assert status.text().startswith("Using")
        assert status.styleSheet() == dlg._muted_style
    finally:
        _close(dlg)


def test_path_field_and_browse_button_are_named(qapp, tmp_path):  # noqa: F811
    dlg = _dialog(tmp_path, translate__model="hy-mt1.5-1.8b-q4")
    try:
        edit = _server_edit(dlg)
        assert edit.accessibleName() and edit.toolTip()
        browse = next(
            b for b in dlg.findChildren(QPushButton) if b.text().startswith("Browse")
            and b.accessibleName() == "Browse for llama-server"
        )
        assert browse.toolTip()
    finally:
        _close(dlg)
