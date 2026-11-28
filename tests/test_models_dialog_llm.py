"""Models window behaviour for llama.cpp models: download phases and delete."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import threading

import pytest
from PySide6.QtWidgets import QMessageBox

from tests.test_models_dialog_warnings import _dlg, _NoThread, _row, qapp  # noqa: F401
from vrcc.core.events import DownloadProgress
from vrcc.gui import download_phases, models_delete

HY = "hy-mt1.5-1.8b-q4"
QWEN = "qwen3-asr-0.6b-q8"


def test_tracker_moves_to_server_when_the_byte_count_restarts():
    t = download_phases.PhaseTracker()
    assert not t.feed(50, 100)
    assert not t.feed(100, 100)
    assert t.feed(10, 600)
    assert t.phase == download_phases.SERVER
    assert not t.feed(300, 600)


def test_tracker_ignores_a_growing_total_inside_the_model_phase():
    t = download_phases.PhaseTracker()
    t.feed(40, 100)
    assert not t.feed(60, 300)
    assert t.phase == download_phases.MODEL


def test_tracker_can_start_in_the_server_phase():
    t = download_phases.PhaseTracker(download_phases.SERVER)
    assert not t.feed(5, 10)
    assert t.phase == download_phases.SERVER


def test_status_names_each_phase_and_plain_models_stay_unlabelled():
    assert "model files" in download_phases.status_text("X", download_phases.MODEL)
    assert "llama.cpp server" in download_phases.status_text("X", download_phases.SERVER)
    assert ":" not in download_phases.status_text("X", None).split(".")[0]


def test_dialog_labels_the_phase_as_progress_arrives(qapp, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(threading, "Thread", _NoThread)
    dlg, _store, bridge = _dlg(tmp_path)
    try:
        row = _row(dlg, HY)
        dlg._start_download(row)
        assert "model files" in dlg._status.text()
        dlg._on_progress(DownloadProgress(HY, 100, 100))
        dlg._on_progress(DownloadProgress(HY, 5, 600))
        assert "llama.cpp server" in dlg._status.text()
    finally:
        dlg._downloading_id = None
        dlg.close()
        dlg.deleteLater()
        bridge.detach()


def _answer(monkeypatch, bodies):
    def question(_parent, _title, body, *_a):
        bodies.append(body)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))


def test_active_llama_model_warning_does_not_promise_captions_stop(
    qapp, tmp_path, monkeypatch  # noqa: F811
):
    dlg, store, bridge = _dlg(tmp_path)
    try:
        store.config.translate.model = HY
        dlg._dm.downloaded.add(HY)
        bodies = []
        _answer(monkeypatch, bodies)
        dlg._delete(_row(dlg, HY))
        assert "stop them first" in bodies[0]
        assert "Captions stop until" not in bodies[0]
    finally:
        dlg.close()
        dlg.deleteLater()
        bridge.detach()


def test_release_runs_before_the_files_go(qapp, tmp_path, monkeypatch):  # noqa: F811
    calls = []
    dlg, store, bridge = _dlg(tmp_path)
    try:
        dlg._release_engines = lambda kind, mid: calls.append(("release", kind))
        dlg._dm.delete = lambda kind, mid: calls.append(("delete", kind))
        dlg._dm.downloaded.add(QWEN)
        _answer(monkeypatch, [])
        dlg._delete(_row(dlg, QWEN))
        assert calls == [("release", "whisper"), ("delete", "whisper")]
    finally:
        dlg.close()
        dlg.deleteLater()
        bridge.detach()


@pytest.mark.parametrize("model_id", [HY, QWEN])
def test_access_denied_gets_the_stop_captions_message(
    qapp, tmp_path, monkeypatch, model_id  # noqa: F811
):
    shown = []
    monkeypatch.setattr(
        QMessageBox, "warning",
        staticmethod(lambda _p, title, text, *_a: shown.append(text)),
    )
    dlg, _store, bridge = _dlg(tmp_path)
    try:
        def deny(kind, mid):
            raise PermissionError(5, "Access is denied")

        dlg._dm.delete = deny
        dlg._dm.downloaded.add(model_id)
        _answer(monkeypatch, [])
        dlg._delete(_row(dlg, model_id))
        assert "Stop captions" in shown[0]
        assert "denied" not in shown[0]
    finally:
        dlg.close()
        dlg.deleteLater()
        bridge.detach()


def test_other_models_keep_the_raw_error():
    exc = PermissionError(5, "Access is denied")
    assert "denied" in models_delete.failure_text("Small", exc, False)
