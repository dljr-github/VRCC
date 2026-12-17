"""Pinned llama.cpp fetch: integrity, safe extraction, variant choice, the
manager's use of it, and the Settings row. No network, no model."""

from __future__ import annotations

import hashlib
from dataclasses import replace
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from tests.conftest import wait_until
from vrcc.core.bus import EventBus
from vrcc.core.config import ConfigStore, default_paths
from vrcc.download.manager import DownloadManager
from vrcc.translate import llm_proc, llm_release
from vrcc.translate.registry import MT_MODELS

SPEC = MT_MODELS["hy-mt1.5-1.8b-q4"]
# find_servers looks for the name of this OS; the pinned archives always carry the .exe.
EXE = llm_proc._SERVER_NAME
RELEASE_EXE = llm_release.SERVER_EXE


def make_zip(path, members):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


@pytest.fixture
def fake_release(tmp_path, monkeypatch):
    """Serve the pinned asset names from local files with matching pins."""
    served = tmp_path / "served"
    served.mkdir()
    pins = {}
    members = {
        "llama-b12171-bin-win-cpu-x64.zip": {RELEASE_EXE: b"cpu", "ggml.dll": b"x"},
        "llama-b12171-bin-win-cuda-13.5-x64.zip": {RELEASE_EXE: b"cuda", "ggml-cuda.dll": b"x"},
        "cudart-llama-bin-win-cuda-13.5-x64.zip": {"cudart64_13.dll": b"x"},
    }
    for name, files in members.items():
        zpath = make_zip(served / name, files)
        data = zpath.read_bytes()
        pins[name] = (len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(llm_release, "ASSETS", pins)
    monkeypatch.setattr(llm_release, "_BASE", served.as_uri() + "/")
    return served


def test_pinned_assets_cover_every_variant_and_look_like_digests():
    for names in llm_release.VARIANTS.values():
        for name in names:
            size, digest = llm_release.ASSETS[name]
            assert size > 0 and len(digest) == 64 and int(digest, 16) >= 0
            assert llm_release.TAG in name or name.startswith("cudart")
    assert llm_release.variant_bytes("cuda") > 500_000_000
    assert llm_release.variant_bytes("cpu") < 30_000_000


def test_cuda_build_needs_a_recent_card_and_driver():
    ok = llm_release.cuda_eligible
    assert ok(1, (12, 0), "621.14")
    assert not ok(0, None, None)
    assert not ok(1, (6, 1), "621.14")
    assert not ok(1, (8, 6), "570.12")
    assert not ok(1, (8, 6), None)
    assert not ok(1, (8, 6), "garbage")


def test_install_cpu_variant_lands_the_tree(tmp_path, fake_release):
    models = tmp_path / "models"
    seen = []
    server = llm_release.install("cpu", models, lambda d, t: seen.append((d, t)))
    assert server == models / "llama-server" / RELEASE_EXE
    assert server.read_bytes() == b"cpu"
    assert seen and seen[-1][0] == seen[-1][1]
    assert [p.name for p in models.iterdir()] == ["llama-server"]


def test_install_cuda_variant_merges_both_archives_and_replaces_old(tmp_path, fake_release):
    models = tmp_path / "models"
    llm_release.install("cpu", models, lambda d, t: None)
    server = llm_release.install("cuda", models, lambda d, t: None)
    names = {p.name for p in server.parent.iterdir()}
    assert names == {RELEASE_EXE, "ggml-cuda.dll", "cudart64_13.dll"}
    assert server.read_bytes() == b"cuda"


def test_a_tampered_download_is_rejected_and_leaves_nothing(tmp_path, fake_release):
    name = "llama-b12171-bin-win-cpu-x64.zip"
    data = (fake_release / name).read_bytes()
    (fake_release / name).write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    models = tmp_path / "models"
    with pytest.raises(RuntimeError, match="integrity"):
        llm_release.install("cpu", models, lambda d, t: None)
    assert list(models.iterdir()) == []


@pytest.mark.parametrize(
    "evil", ["../escape.dll", "..\\escape.dll", "/abs.dll", "C:/abs.dll", "a/../../b.dll"]
)
def test_extraction_refuses_paths_that_leave_the_directory(tmp_path, evil):
    archive = make_zip(tmp_path / "bad.zip", {RELEASE_EXE: b"ok", evil: b"x"})
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(RuntimeError, match="unsafe path"):
        llm_release.safe_extract(archive, dest)
    assert list(dest.iterdir()) == []
    assert not (tmp_path / "escape.dll").exists()


def test_extraction_refuses_symlinks_and_oversized_archives(tmp_path, monkeypatch):
    archive = tmp_path / "link.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        info = zipfile.ZipInfo("link.dll")
        info.external_attr = 0o120777 << 16
        zf.writestr(info, "target")
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(RuntimeError, match="unsafe path"):
        llm_release.safe_extract(archive, dest)
    big = make_zip(tmp_path / "big.zip", {RELEASE_EXE: b"x" * 10})
    monkeypatch.setattr(llm_release, "_MAX_UNPACKED", 5)
    with pytest.raises(RuntimeError, match="size limit"):
        llm_release.safe_extract(big, dest)


def test_missing_server_exe_aborts_the_install(tmp_path, monkeypatch, fake_release):
    pins = dict(llm_release.ASSETS)
    name = "llama-b12171-bin-win-cpu-x64.zip"
    zpath = make_zip(fake_release / name, {"ggml.dll": b"x"})
    data = zpath.read_bytes()
    pins[name] = (len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(llm_release, "ASSETS", pins)
    with pytest.raises(RuntimeError, match="missing"):
        llm_release.install("cpu", tmp_path / "models", lambda d, t: None)
    assert not (tmp_path / "models" / "llama-server").exists()


def put_old_install(models):
    old = models / "llama-server"
    old.mkdir(parents=True)
    (old / "marker.txt").write_bytes(b"old")
    return old


def fail_replace(monkeypatch, nth, error):
    """Make the nth os.replace call raise ``error``; every other call is real."""
    real = os.replace
    calls = []

    def replace(src, dst):
        calls.append((src, dst))
        if len(calls) == nth:
            raise error
        real(src, dst)

    monkeypatch.setattr(llm_release.os, "replace", replace)
    return calls


def test_an_install_that_cannot_be_moved_is_left_whole(tmp_path, monkeypatch, fake_release):
    models = tmp_path / "models"
    old = put_old_install(models)
    calls = fail_replace(monkeypatch, 1, PermissionError(13, "in use"))
    with pytest.raises(PermissionError):
        llm_release.install("cpu", models, lambda d, t: None)
    assert calls[0][0] == old and len(calls) == 1
    assert {p.name for p in old.iterdir()} == {"marker.txt"}
    assert (old / "marker.txt").read_bytes() == b"old"
    assert {p.name for p in models.iterdir()} == {"llama-server"}


class _SharingViolation(PermissionError):
    """A Windows sharing violation (WinError 32) as os.replace raises it."""

    winerror = 32


def fail_with(monkeypatch, error, times):
    """Raise ``error`` from the first ``times`` os.replace calls, then move for real."""
    real = os.replace
    calls = []

    def replace(src, dst):
        calls.append((src, dst))
        if len(calls) <= times:
            raise error
        real(src, dst)

    monkeypatch.setattr(llm_release.os, "replace", replace)
    return calls


def test_a_brief_sharing_violation_during_the_swap_is_retried(
    tmp_path, monkeypatch, fake_release
):
    monkeypatch.setattr(llm_release, "_REPLACE_RETRY_DELAY", 0, raising=False)
    models = tmp_path / "models"
    old = put_old_install(models)
    calls = fail_with(monkeypatch, _SharingViolation(13, "in use"), 2)
    server = llm_release.install("cpu", models, lambda d, t: None)
    assert len(calls) == 4
    assert server == old / RELEASE_EXE and server.read_bytes() == b"cpu"
    assert {p.name for p in old.iterdir()} == {RELEASE_EXE, "ggml.dll"}
    assert [p.name for p in models.iterdir()] == ["llama-server"]


def test_a_persistent_sharing_violation_still_leaves_the_old_install_whole(
    tmp_path, monkeypatch, fake_release
):
    monkeypatch.setattr(llm_release, "_REPLACE_RETRY_DELAY", 0.01, raising=False)
    monkeypatch.setattr(llm_release, "_REPLACE_RETRY_SECONDS", 0.05, raising=False)
    models = tmp_path / "models"
    old = put_old_install(models)
    calls = fail_with(monkeypatch, _SharingViolation(13, "in use"), 99)
    with pytest.raises(PermissionError):
        llm_release.install("cpu", models, lambda d, t: None)
    assert len(calls) >= 2 and calls[0][0] == old
    assert {p.name for p in old.iterdir()} == {"marker.txt"}
    assert (old / "marker.txt").read_bytes() == b"old"
    assert {p.name for p in models.iterdir()} == {"llama-server"}


def test_a_failed_swap_puts_the_old_install_back(tmp_path, monkeypatch, fake_release):
    models = tmp_path / "models"
    old = put_old_install(models)
    calls = fail_replace(monkeypatch, 2, OSError("held by a scanner"))
    with pytest.raises(OSError, match="held by a scanner"):
        llm_release.install("cpu", models, lambda d, t: None)
    assert len(calls) == 3 and calls[2][1] == old
    assert {p.name for p in old.iterdir()} == {"marker.txt"}
    assert (old / "marker.txt").read_bytes() == b"old"
    assert {p.name for p in models.iterdir()} == {"llama-server"}


def test_a_good_swap_replaces_the_old_install_and_leaves_no_scratch(
    tmp_path, fake_release
):
    models = tmp_path / "models"
    old = put_old_install(models)
    server = llm_release.install("cpu", models, lambda d, t: None)
    assert server == old / RELEASE_EXE and server.read_bytes() == b"cpu"
    assert not (old / "marker.txt").exists()
    assert {p.name for p in models.iterdir()} == {"llama-server"}


def test_install_clears_the_scratch_folders_earlier_installs_left(tmp_path, fake_release):
    models = tmp_path / "models"
    stale = models / f"{llm_release._SCRATCH_PREFIX}abc123"
    stale.mkdir(parents=True)
    (stale / "left.bin").write_bytes(b"x")
    kept = models / "llama-server-b6000"
    kept.mkdir()
    (kept / RELEASE_EXE).write_bytes(b"mine")
    llm_release.install("cpu", models, lambda d, t: None)
    assert not stale.exists()
    assert {p.name for p in models.iterdir()} == {"llama-server", kept.name}
    assert [p.name for p in kept.iterdir()] == [RELEASE_EXE]
    assert (kept / RELEASE_EXE).read_bytes() == b"mine"


def can_append(path):
    """Whether ``path`` opens for writing; a running program's image refuses."""
    try:
        open(path, "ab").close()
    except OSError:
        return False
    return True


@pytest.mark.skipif(os.name != "nt", reason="needs a Windows program image")
def test_a_running_server_does_not_block_a_swap_and_is_swept_after_it_exits(
    tmp_path, fake_release
):
    models = tmp_path / "models"
    old = models / "llama-server"
    old.mkdir(parents=True)
    exe = old / RELEASE_EXE
    base = Path(sys.base_prefix)
    dll = base / f"python{sys.version_info.major}{sys.version_info.minor}.dll"
    if not (base / "python.exe").is_file() or not dll.is_file():
        pytest.skip("no interpreter image to run from the server folder")
    shutil.copy(base / "python.exe", exe)
    shutil.copy(dll, old)
    proc = subprocess.Popen(
        [str(exe), "-c", "import time; time.sleep(30)"],
        executable=str(exe),
        env={**os.environ, "PYTHONHOME": sys.base_prefix},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        if wait_until(lambda: proc.poll() is not None, timeout=0.5):
            pytest.skip("the copied interpreter did not start")
        server = llm_release.install("cpu", models, lambda d, t: None)
        assert server == old / RELEASE_EXE and server.read_bytes() == b"cpu"
        assert {p.name for p in old.iterdir()} == {RELEASE_EXE, "ggml.dll"}
        (scratch,) = [p for p in models.iterdir() if p != old]
        assert scratch.name.startswith(llm_release._SCRATCH_PREFIX)
        parked = scratch / "old" / RELEASE_EXE
        assert parked.is_file() and not can_append(parked)
    finally:
        proc.kill()
        proc.wait()
    left = [p for p in scratch.rglob("*") if p.is_file()]
    assert wait_until(lambda: all(can_append(p) for p in left), timeout=5)
    llm_release.install("cpu", models, lambda d, t: None)
    assert not scratch.exists()
    assert {p.name for p in models.iterdir()} == {"llama-server"}


def manager(tmp_path, cuda, hint=""):
    return DownloadManager(
        tmp_path, EventBus(), llm_server_hint=lambda: hint, cuda_probe=lambda: cuda
    )


def put_gguf(root):
    folder = root / "mt" / SPEC.id
    folder.mkdir(parents=True)
    (folder / SPEC.gguf_file).write_bytes(b"x")


def put_server(root, gpu):
    folder = root / "llama-server"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / EXE).write_bytes(b"")
    if gpu:
        (folder / "ggml-cuda.dll").write_bytes(b"")


def test_model_without_a_server_is_not_downloaded(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    put_gguf(tmp_path)
    assert not manager(tmp_path, cuda=False).is_mt_downloaded(SPEC)
    put_server(tmp_path, gpu=False)
    assert manager(tmp_path, cuda=False).is_mt_downloaded(SPEC)


def test_a_cpu_server_does_not_satisfy_a_cuda_machine(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    put_gguf(tmp_path)
    put_server(tmp_path, gpu=False)
    assert not manager(tmp_path, cuda=True).is_mt_downloaded(SPEC)
    put_server(tmp_path, gpu=True)
    assert manager(tmp_path, cuda=True).is_mt_downloaded(SPEC)


def test_a_configured_path_always_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    put_gguf(tmp_path)
    exe = tmp_path / "mine" / EXE
    exe.parent.mkdir()
    exe.write_bytes(b"")
    assert manager(tmp_path, cuda=True, hint=str(exe)).is_mt_downloaded(SPEC)
    assert not manager(tmp_path, cuda=True, hint=str(exe) + "x").is_mt_downloaded(SPEC)


@pytest.mark.parametrize("cuda, variant", [(True, "cuda"), (False, "cpu")])
def test_ensure_mt_fetches_model_then_the_right_server(tmp_path, monkeypatch, cuda, variant):
    from vrcc.download import manager as mod

    monkeypatch.setenv("PATH", "")
    calls = []

    spec = replace(
        SPEC, gguf_size=1, gguf_sha256=hashlib.sha256(b"x").hexdigest()
    )

    def fake_snapshot(**kw):
        calls.append("gguf")
        out = Path(kw["local_dir"])
        out.mkdir(parents=True)
        (out / SPEC.gguf_file).write_bytes(b"x")

    def fake_install(v, models_dir, progress):
        calls.append(v)
        progress(1, 2)
        put_server(tmp_path, gpu=v == "cuda")

    monkeypatch.setattr(mod, "snapshot_download", fake_snapshot)
    monkeypatch.setattr(mod.llm_release, "install", fake_install)
    dm = manager(tmp_path, cuda=cuda)
    dm.ensure_mt(spec)
    assert calls == ["gguf", variant]
    assert dm.is_mt_downloaded(spec)
    dm.ensure_mt(spec)
    assert calls == ["gguf", variant]


def test_delete_removes_the_downloaded_server_too(tmp_path):
    put_gguf(tmp_path)
    put_server(tmp_path, gpu=True)
    manager(tmp_path, cuda=True).delete("mt", SPEC.id)
    assert not (tmp_path / "llama-server").exists()


def test_cpu_only_build_never_claims_the_gpu(tmp_path):
    from vrcc.core.config import TranslateConfig
    from tests.test_llm_engine import FakeServer
    from vrcc.core.events import EngineStateChanged
    from vrcc.translate.llm_engine import LlmTranslateEngine

    put_gguf(tmp_path)
    put_server(tmp_path, gpu=False)
    bus = EventBus()
    seen = []
    bus.subscribe(EngineStateChanged, seen.append)
    fake = FakeServer()
    eng = LlmTranslateEngine(SPEC, tmp_path, TranslateConfig(), bus, launcher=fake.launch)
    import vrcc.translate.llm_engine as mod

    orig = mod.resolved_device
    mod.resolved_device = lambda *a, **k: "cuda"
    try:
        eng.load()
    finally:
        mod.resolved_device = orig
        eng.unload()
    assert fake.cmd[fake.cmd.index("--n-gpu-layers") + 1] == "0"
    assert seen[-1].detail == "llama.cpp cpu"


def test_settings_row_follows_the_model_and_reports_what_it_found(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLabel, QLineEdit

    QApplication.instance() or QApplication([])
    from vrcc.gui.settings import SettingsDialog

    monkeypatch.setenv("PATH", "")
    store = ConfigStore(default_paths(portable=True, app_dir=tmp_path).config_file)
    dlg = SettingsDialog(store)
    try:
        combo = dlg._translate_model_combo
        edits = [e for e in dlg.findChildren(QLineEdit) if e.placeholderText() == "Auto"]
        assert len(edits) == 1
        edit = edits[0]
        row = edit.parentWidget()
        assert combo.findData(SPEC.id) >= 0
        assert row.isHidden()
        combo.setCurrentIndex(combo.findData(SPEC.id))
        assert not row.isHidden()
        exe = tmp_path / EXE
        exe.write_bytes(b"")
        edit.setText(str(exe))
        assert dlg._cfg.translate.llm_server_path == str(exe)
        QTest.qWait(300)
        status = [l.text() for l in row.findChildren(QLabel)]
        assert any(str(exe) in t for t in status)
        edit.setText(str(tmp_path / "nope.exe"))
        QTest.qWait(300)
        assert any("No file at that path" in l.text() for l in row.findChildren(QLabel))
    finally:
        dlg.close()
        dlg.deleteLater()
