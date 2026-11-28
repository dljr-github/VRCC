"""First-run download failure, retry and cancel leave no dead end and nothing that
looks installed: the wizard hands its controls back and restores config, a retry
completes, and a truncated Qwen3-ASR download is not reported as present."""

from __future__ import annotations

import os
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace

import pytest

from tests.test_firstrun_device_ui import _teardown
from tests.test_firstrun_qwen3 import _qwen_wizard, qapp  # noqa: F401
from vrcc.core.bus import EventBus
from vrcc.download import manager
from vrcc.gui import firstrun_hymt
from vrcc.stt.registry import WHISPER_MODELS


@pytest.fixture(autouse=True)
def _unrestricted_locale(monkeypatch):
    monkeypatch.setattr(firstrun_hymt, "licence_restricted", lambda: False)


def _warnings(monkeypatch) -> list[str]:
    from PySide6.QtWidgets import QMessageBox

    seen: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _w, _t, text: seen.append(text))
    return seen


def test_failure_restores_config_and_the_wizard_can_retry(
    qapp, tmp_path, monkeypatch  # noqa: F811
):
    from vrcc.gui import firstrun_download

    wiz, store, dm, bridge = _qwen_wizard(tmp_path, monkeypatch)
    seen = _warnings(monkeypatch)
    try:
        before = (store.config.stt.model, store.config.translate.model)
        real_ensure = dm.ensure_whisper
        fail = {"on": True}

        def flaky(model_id):
            if model_id == "qwen3-asr-1.7b-q8" and fail["on"]:
                raise OSError("connection reset")
            return real_ensure(model_id)

        monkeypatch.setattr(dm, "ensure_whisper", flaky)
        monkeypatch.setattr(
            firstrun_download, "threading", types.SimpleNamespace(Thread=_Inline)
        )

        firstrun_download.on_download_and_start(wiz)
        qapp.processEvents()

        assert not wiz._downloading
        assert (store.config.stt.model, store.config.translate.model) == before
        assert wiz._download_btn.isEnabled()
        assert wiz._cancel_btn.isEnabled()
        assert wiz._whisper_bar.isHidden() and wiz._mt_bar.isHidden()
        assert "connection reset" in seen[0]
        assert "Recommended for your PC" in seen[0]
        assert not dm.is_whisper_downloaded("qwen3-asr-1.7b-q8")

        fail["on"] = False
        firstrun_download.on_download_and_start(wiz)
        qapp.processEvents()
        assert wiz.result() == 1
        assert store.config.stt.model == "qwen3-asr-1.7b-q8"
        assert dm.is_whisper_downloaded("qwen3-asr-1.7b-q8")
    finally:
        _teardown(wiz, bridge)


def test_cancel_works_after_a_failure(qapp, tmp_path, monkeypatch):  # noqa: F811
    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    _warnings(monkeypatch)
    try:
        wiz.show()
        wiz._on_download_done(False, "no route to host")
        wiz.reject()
        assert not wiz.isVisible()
    finally:
        _teardown(wiz, bridge)


def test_cancel_during_a_download_closes_the_wizard_and_stops_the_worker(
    qapp, tmp_path, monkeypatch  # noqa: F811
):
    import threading

    from vrcc.gui import firstrun_download

    wiz, store, dm, bridge = _qwen_wizard(tmp_path, monkeypatch)
    seen = _warnings(monkeypatch)
    started, release = threading.Event(), threading.Event()
    outcome = []

    def body():
        started.set()
        release.wait(5)
        try:
            dm.cancel.check()
        except Exception as exc:
            outcome.append(type(exc).__name__)
            raise

    try:
        before = (store.config.stt.model, store.config.translate.model)
        monkeypatch.setattr(wiz, "_download_body", body)
        wiz.show()
        firstrun_download.on_download_and_start(wiz)
        assert started.wait(5)
        assert wiz._cancel_btn.isEnabled()

        wiz.reject()
        assert wiz.result() == 0 and not wiz.isVisible()
        assert (store.config.stt.model, store.config.translate.model) == before

        release.set()
        for _ in range(50):
            qapp.processEvents()
            if outcome:
                break
            threading.Event().wait(0.05)
        qapp.processEvents()
        assert outcome == ["DownloadCancelled"]
        assert seen == []
        assert wiz.result() == 0
    finally:
        release.set()
        _teardown(wiz, bridge)


def test_a_cancel_stops_the_plan_between_models(
    qapp, tmp_path, monkeypatch  # noqa: F811
):
    from vrcc.download.fetch_util import DownloadCancelled
    from vrcc.gui import firstrun_download, firstrun_plan

    wiz, _s, dm, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        backup = firstrun_plan.backup_voice(wiz)
        real = dm.ensure_whisper

        def cancel_after_backup(model_id):
            result = real(model_id)
            dm.cancel.set()
            return result

        monkeypatch.setattr(dm, "ensure_whisper", cancel_after_backup)
        with pytest.raises(DownloadCancelled):
            firstrun_download.download_body(wiz)
        assert dm.is_whisper_downloaded(backup)
        assert not dm.is_whisper_downloaded(wiz.voice_model)
    finally:
        _teardown(wiz, bridge)


class _Inline:
    """A Thread that runs its target on start, so the worker's signal lands
    before the test looks."""

    def __init__(self, target, **_kw) -> None:
        self._target = target

    def start(self) -> None:
        self._target()


def test_progress_bars_follow_a_backup_then_the_llama_model(
    qapp, tmp_path, monkeypatch  # noqa: F811
):
    from vrcc.core.events import DownloadProgress
    from vrcc.gui import firstrun_download, firstrun_plan

    wiz, _s, _d, bridge = _qwen_wizard(tmp_path, monkeypatch)
    try:
        backup = firstrun_plan.backup_voice(wiz)
        monkeypatch.setattr(wiz, "_download_body", lambda: None)
        wiz._on_download_and_start()
        # faster-whisper reports no bytes, so the first fetch shows as busy.
        assert WHISPER_MODELS[backup].backend == "whisper"
        assert wiz._whisper_bar.maximum() == 0
        firstrun_download.on_progress(wiz, DownloadProgress(backup, 1, 1, True))
        assert wiz._whisper_bar.maximum() == 100
        assert wiz._whisper_bar.value() == 0
        firstrun_download.on_progress(
            wiz, DownloadProgress("qwen3-asr-1.7b-q8", 50, 100)
        )
        assert wiz._whisper_bar.value() == 50
        firstrun_download.on_progress(
            wiz, DownloadProgress("qwen3-asr-1.7b-q8", 100, 100, True)
        )
        assert wiz._whisper_bar.value() == 100
    finally:
        wiz._downloading = False
        _teardown(wiz, bridge)


# -- the real manager: nothing partial looks installed -----------------------------

QWEN = WHISPER_MODELS["qwen3-asr-0.6b-q8"]
# Real file names at tiny sizes: the real ones total about 1 GB.
TINY = replace(QWEN, files=tuple((n, 8 * i) for i, (n, _) in enumerate(QWEN.files, 1)))


def _real_manager(tmp_path, monkeypatch):
    monkeypatch.setitem(WHISPER_MODELS, TINY.id, TINY)
    state = {"server": False}
    dm = manager.DownloadManager(tmp_path / "models", EventBus(), cuda_probe=lambda: True)
    monkeypatch.setattr(
        manager.DownloadManager, "_llm_server_present", lambda self: state["server"]
    )
    return dm, state


def _write(target, files, *, cut=False):
    target.mkdir(parents=True, exist_ok=True)
    for i, (name, size) in enumerate(files):
        (target / name).write_bytes(b"x" * (size - 1 if cut and i == 0 else size))


def test_a_truncated_download_is_not_reported_as_installed(tmp_path, monkeypatch):
    dm, state = _real_manager(tmp_path, monkeypatch)
    attempts = {"n": 0}

    def snapshot(self, spec, target, patterns, **_kw):
        attempts["n"] += 1
        _write(target, TINY.files, cut=attempts["n"] == 1)

    monkeypatch.setattr(manager.DownloadManager, "_snapshot", snapshot)
    monkeypatch.setattr(
        manager.DownloadManager, "_ensure_llm_server",
        lambda self, model_id: state.update(server=True),
    )
    with pytest.raises(RuntimeError):
        dm.ensure_whisper(TINY.id)
    assert not dm.is_whisper_downloaded(TINY.id)
    dm.ensure_whisper(TINY.id)
    assert dm.is_whisper_downloaded(TINY.id)


def test_a_failed_server_install_leaves_the_model_not_installed(tmp_path, monkeypatch):
    dm, state = _real_manager(tmp_path, monkeypatch)
    monkeypatch.setattr(
        manager.DownloadManager, "_snapshot",
        lambda self, spec, target, patterns, **_kw: _write(target, TINY.files),
    )
    fail = {"on": True}

    def install(self, model_id):
        if fail["on"]:
            raise OSError("the server archive failed its integrity check")
        state["server"] = True

    monkeypatch.setattr(manager.DownloadManager, "_ensure_llm_server", install)
    with pytest.raises(OSError):
        dm.ensure_whisper(TINY.id)
    assert not dm.is_whisper_downloaded(TINY.id)
    fail["on"] = False
    dm.ensure_whisper(TINY.id)
    assert dm.is_whisper_downloaded(TINY.id)


def test_a_cancel_stops_a_real_download_at_the_next_step_and_installs_nothing(
    tmp_path, monkeypatch
):
    from vrcc.download.fetch_util import DownloadCancelled

    dm, _state = _real_manager(tmp_path, monkeypatch)
    dm.cancel.set()
    with pytest.raises(DownloadCancelled):
        dm.ensure_whisper(TINY.id)
    assert not dm.is_whisper_downloaded(TINY.id)
    assert not (tmp_path / "models" / "whisper" / TINY.id).exists()
    dm.cancel.clear()


def test_a_cancel_interrupts_a_transfer_in_flight(tmp_path, monkeypatch):
    from vrcc.download.fetch_util import DownloadCancelled

    dm, _state = _real_manager(tmp_path, monkeypatch)
    bar = dm._progress_tqdm("x")(total=100, unit="B")
    bar.update(10)
    dm.cancel.set()
    with pytest.raises(DownloadCancelled):
        bar.update(10)


def test_a_cancel_interrupts_an_archive_stream(tmp_path, monkeypatch):
    import io

    from vrcc.download.fetch_util import CancelFlag, DownloadCancelled

    cancel = CancelFlag()
    reader = manager._ProgressReader(io.BytesIO(b"x" * 64), EventBus(), "m", 64, cancel)
    assert reader.read(8)
    cancel.set()
    with pytest.raises(DownloadCancelled):
        reader.read(8)


def test_a_cancel_mid_transfer_leaves_the_voice_model_not_installed(
    tmp_path, monkeypatch
):
    from vrcc.download.fetch_util import DownloadCancelled

    dm, state = _real_manager(tmp_path, monkeypatch)
    attempts = {"n": 0}

    def snapshot(self, spec, target, patterns, **_kw):
        attempts["n"] += 1
        if attempts["n"] == 1:
            _write(target, TINY.files[:1])
            raise DownloadCancelled("The download was cancelled.")
        _write(target, TINY.files)

    monkeypatch.setattr(manager.DownloadManager, "_snapshot", snapshot)
    monkeypatch.setattr(
        manager.DownloadManager, "_ensure_llm_server",
        lambda self, model_id: state.update(server=True),
    )
    with pytest.raises(DownloadCancelled):
        dm.ensure_whisper(TINY.id)
    assert not dm.is_whisper_downloaded(TINY.id)
    dm.ensure_whisper(TINY.id)
    assert dm.is_whisper_downloaded(TINY.id)


def test_a_cancel_never_retries_on_the_mirror():
    from vrcc.download import fetch_util

    calls = []

    def cancelled():
        calls.append(1)
        raise fetch_util.DownloadCancelled("stop")

    def wrapped():
        calls.append(1)
        try:
            raise fetch_util.DownloadCancelled("stop")
        except fetch_util.DownloadCancelled as exc:
            raise OSError("transfer failed") from exc

    for primary in (cancelled, wrapped):
        calls.clear()
        with pytest.raises(Exception):
            fetch_util.with_mirror_fallback(primary)
        assert len(calls) == 1


def test_an_ordinary_failure_still_retries_on_the_mirror():
    from vrcc.download import fetch_util

    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise OSError("connection reset")
        return "ok"

    assert fetch_util.with_mirror_fallback(flaky) == "ok"
    assert len(calls) == 2
