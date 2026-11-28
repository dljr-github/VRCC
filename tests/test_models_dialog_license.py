"""The license prompt in front of the experimental llama.cpp downloads.

The Models window asks before it fetches HY-MT1.5 or Qwen3-ASR. A No has to
stop the download, and an ordinary model must not be asked at all.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import threading

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from vrcc.core.bus import EventBus
from vrcc.core.config import ConfigStore, default_paths
from vrcc.gui import model_fit

_YES = QMessageBox.StandardButton.Yes
_NO = QMessageBox.StandardButton.No

_EXPERIMENTAL = [("mt", "hy-mt1.5-1.8b-q4"), ("whisper", "qwen3-asr-0.6b-q8")]
_ORDINARY = [("mt", "nllb-600M-int8"), ("whisper", "small")]


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class _FakeDM:
    def __init__(self, models_dir=None):
        self.downloaded = set()
        self.models_dir = models_dir
        self.ensured = []

    def is_whisper_downloaded(self, mid):
        return mid in self.downloaded

    def is_mt_downloaded(self, spec):
        return spec.id in self.downloaded

    def ensure_whisper(self, mid):
        self.ensured.append(("whisper", mid))

    def ensure_mt(self, spec):
        self.ensured.append(("mt", spec.id))


class _InlineThread:
    """Runs the worker where it is started, so no download thread outlives
    the test."""

    def __init__(self, target=None, name=None, daemon=None):
        self._target = target

    def start(self):
        self._target()


def _dlg(tmp_path, monkeypatch, answer):
    from vrcc.gui.bridge import BusBridge
    from vrcc.gui.models_dialog import ModelsDialog

    asked = []

    def fake_question(parent, title, text, *a, **k):
        asked.append((title, text))
        return answer

    monkeypatch.setattr(QMessageBox, "question", fake_question)
    # The free-space check reads the real disk and could add a second question.
    monkeypatch.setattr(model_fit, "disk_warning", lambda *a, **k: None)
    monkeypatch.setattr(threading, "Thread", _InlineThread)
    store = ConfigStore(default_paths(portable=True, app_dir=tmp_path).config_file)
    store.config.stt.source_language = "auto"
    bridge = BusBridge(EventBus())
    dm = _FakeDM(tmp_path / "models")
    return ModelsDialog(dm, bridge, config_store=store), bridge, dm, asked


def _row(dlg, kind, model_id):
    return next(r for r in dlg._rows if r.kind == kind and r.model_id == model_id)


@pytest.mark.parametrize("kind, model_id", _EXPERIMENTAL)
def test_declining_the_terms_downloads_nothing(qapp, tmp_path, monkeypatch, kind, model_id):
    dlg, bridge, dm, asked = _dlg(tmp_path, monkeypatch, _NO)
    try:
        row = _row(dlg, kind, model_id)
        dlg._download(row)
        assert asked == [("License terms", model_fit.license_prompt(row.spec))]
        assert dm.ensured == []
        assert dlg._downloading_id is None
    finally:
        dlg.close(); dlg.deleteLater(); bridge.detach()


@pytest.mark.parametrize("kind, model_id", _EXPERIMENTAL)
def test_accepting_the_terms_starts_the_download(qapp, tmp_path, monkeypatch, kind, model_id):
    dlg, bridge, dm, asked = _dlg(tmp_path, monkeypatch, _YES)
    try:
        row = _row(dlg, kind, model_id)
        dlg._download(row)
        assert asked == [("License terms", model_fit.license_prompt(row.spec))]
        assert dm.ensured == [(kind, model_id)]
    finally:
        dlg.close(); dlg.deleteLater(); bridge.detach()


@pytest.mark.parametrize("kind, model_id", _ORDINARY)
def test_an_ordinary_model_downloads_without_a_terms_prompt(
    qapp, tmp_path, monkeypatch, kind, model_id
):
    dlg, bridge, dm, asked = _dlg(tmp_path, monkeypatch, _YES)
    try:
        dlg._download(_row(dlg, kind, model_id))
        assert asked == []
        assert dm.ensured == [(kind, model_id)]
    finally:
        dlg.close(); dlg.deleteLater(); bridge.detach()
