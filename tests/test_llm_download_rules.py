"""Which llama-server build the download side fetches, which CUDA card the
server is pinned to, and what deleting a llama.cpp model does to the shared
server folder. No network, no model."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from tests.conftest import wait_until
from tests.qwen3_fakes import make as make_stt
from tests.qwen3_fakes import models as stt_models
from tests.test_llm_engine import FakeServer as MtFakeServer
from tests.test_llm_engine import make as make_mt
from tests.test_llm_engine import models as mt_models
from vrcc.core import hardware
from vrcc.download import manager
from vrcc.stt import qwen3_llama
from vrcc.stt.registry import WHISPER_MODELS
from vrcc.translate import llm_engine, llm_proc
from vrcc.translate.registry import MT_MODELS

HY = MT_MODELS["hy-mt1.5-1.8b-q4"]
QWEN = WHISPER_MODELS["qwen3-asr-0.6b-q8"]
# The real files total about 1 GB and truncate() allocates that in full on NTFS,
# so the tests use the real names at tiny sizes.
TINY_QWEN = replace(
    QWEN, files=tuple((name, 8 * n) for n, (name, _) in enumerate(QWEN.files, 1))
)


def option(cmd, flag):
    return cmd[cmd.index(flag) + 1]


# -- the build the download side fetches ---------------------------------------------


@pytest.mark.parametrize(
    "runnable, compute, driver, expected",
    [
        (True, (8, 6), "621.14", True),
        (False, (8, 6), "621.14", False),
        (True, (6, 1), "621.14", False),
        (True, (8, 6), "570.12", False),
    ],
)
def test_the_cuda_build_is_fetched_only_for_a_card_the_engines_will_use(
    monkeypatch, runnable, compute, driver, expected
):
    monkeypatch.setattr(hardware, "cuda_device_count", lambda: 1)
    monkeypatch.setattr(hardware, "can_run_cuda", lambda: runnable)
    monkeypatch.setattr(hardware, "compute_capability", lambda index: compute)
    monkeypatch.setattr(hardware, "driver_version", lambda: driver)
    assert manager._cuda_eligible() is expected


# -- the card the server runs on -----------------------------------------------------


def test_the_translation_server_is_pinned_to_the_configured_card(mt_models, monkeypatch):
    monkeypatch.setattr(llm_engine, "resolved_device", lambda *a, **k: "cuda")
    fake = MtFakeServer()
    eng = make_mt(mt_models, fake, device="cuda", device_index=1)
    eng.load()
    try:
        assert option(fake.cmd, "--n-gpu-layers") == "99"
        assert option(fake.cmd, "--device") == "CUDA1"
    finally:
        eng.unload()


def test_the_speech_server_is_pinned_to_the_configured_card(stt_models, monkeypatch):
    (stt_models[0] / "ggml-cuda.dll").write_bytes(b"")
    monkeypatch.setattr(qwen3_llama, "resolved_device", lambda *a, **k: "cuda")
    h = make_stt(stt_models, lambda body: {}, device="cuda", device_index=1)
    try:
        assert option(h.fake.cmd, "--n-gpu-layers") == "99"
        assert option(h.fake.cmd, "--device") == "CUDA1"
    finally:
        h.engine.unload()


def test_a_vulkan_only_build_gets_no_device_flag(mt_models, monkeypatch):
    root, _ = mt_models
    folder = root / "vulkan"
    folder.mkdir()
    server = folder / llm_proc._SERVER_NAME
    server.write_bytes(b"")
    (folder / "ggml-vulkan.dll").write_bytes(b"")
    monkeypatch.setattr(llm_engine, "resolved_device", lambda *a, **k: "cuda")
    fake = MtFakeServer()
    eng = make_mt(
        mt_models, fake, llm_server_path=str(server), device="cuda", device_index=1
    )
    eng.load()
    try:
        assert option(fake.cmd, "--n-gpu-layers") == "99"
        assert "--device" not in fake.cmd
    finally:
        eng.unload()


# -- deleting a llama.cpp model ------------------------------------------------------


def put_server(root):
    folder = root / "llama-server"
    folder.mkdir()
    (folder / llm_proc._SERVER_NAME).write_bytes(b"")
    (folder / "ggml-cuda.dll").write_bytes(b"")
    return folder


def put_hy(root):
    folder = root / "mt" / HY.id
    folder.mkdir(parents=True)
    (folder / HY.gguf_file).write_bytes(b"x")
    return folder


@pytest.fixture
def put_qwen(monkeypatch):
    """Create the Qwen3-ASR model folder at the tiny sizes. The manager judges
    a model complete by file size, so it must look up the tiny spec too."""
    monkeypatch.setitem(manager.WHISPER_MODELS, QWEN.id, TINY_QWEN)

    def put(root):
        folder = root / "whisper" / QWEN.id
        folder.mkdir(parents=True)
        for name, size in TINY_QWEN.files:
            (folder / name).write_bytes(bytes(size))
        return folder

    return put


def tree(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


def refuse_to_move(monkeypatch, *folders):
    """Make os.replace refuse ``folders``, as Windows does for a folder with a
    file held open without delete sharing."""
    real = os.replace

    def replace(src, dst):
        if Path(src) in folders:
            raise PermissionError(13, "in use", str(src))
        real(src, dst)

    monkeypatch.setattr(manager.os, "replace", replace)


def record_moves(monkeypatch):
    """Record every folder handed to os.replace; the move still happens."""
    real = os.replace
    moved = []

    def replace(src, dst):
        moved.append(Path(src))
        real(src, dst)

    monkeypatch.setattr(manager.os, "replace", replace)
    return moved


@pytest.fixture
def cache_clears(monkeypatch):
    calls = []
    monkeypatch.setattr(manager, "clear_server_cache", lambda: calls.append(1))
    return calls


def test_deleting_the_last_llama_cpp_model_removes_the_server(
    tmp_path, make_dm, cache_clears, put_qwen
):
    model = put_qwen(tmp_path)
    server = put_server(tmp_path)
    dm = make_dm()
    assert dm.is_whisper_downloaded(QWEN.id)
    dm.delete("whisper", QWEN.id)
    assert not model.exists()
    assert not server.exists()
    assert cache_clears == [1]


def test_the_server_stays_until_the_last_llama_cpp_model_goes(
    tmp_path, make_dm, put_qwen
):
    put_hy(tmp_path)
    put_qwen(tmp_path)
    server = put_server(tmp_path)
    dm = make_dm()
    dm.delete("whisper", QWEN.id)
    assert (server / llm_proc._SERVER_NAME).is_file()
    dm.delete("mt", HY.id)
    assert not server.exists()


def test_the_bench_tool_copy_of_a_gguf_keeps_the_server(tmp_path, make_dm, put_qwen):
    copy = tmp_path / "llm" / HY.repo.replace("/", "--")
    copy.mkdir(parents=True)
    (copy / HY.gguf_file).write_bytes(b"x")
    put_qwen(tmp_path)
    server = put_server(tmp_path)
    make_dm().delete("whisper", QWEN.id)
    assert (server / llm_proc._SERVER_NAME).is_file()


def test_deleting_an_unrelated_model_leaves_the_server_alone(tmp_path, make_dm):
    server = put_server(tmp_path)
    (tmp_path / "whisper" / "small").mkdir(parents=True)
    make_dm().delete("whisper", "small")
    assert (server / llm_proc._SERVER_NAME).is_file()


@pytest.mark.parametrize("kind, model_id", [("mt", HY.id), ("whisper", QWEN.id)])
def test_a_model_in_use_raises_and_keeps_every_file(
    tmp_path, monkeypatch, make_dm, put_qwen, kind, model_id
):
    hy, qwen = put_hy(tmp_path), put_qwen(tmp_path)
    put_server(tmp_path)
    before = tree(tmp_path)
    refuse_to_move(monkeypatch, hy if kind == "mt" else qwen)
    with pytest.raises(PermissionError):
        make_dm().delete(kind, model_id)
    assert tree(tmp_path) == before


def test_a_server_in_use_keeps_its_folder_without_failing_the_delete(
    tmp_path, monkeypatch, make_dm, caplog, cache_clears
):
    model = put_hy(tmp_path)
    server = put_server(tmp_path)
    before = tree(server)
    moved = record_moves(monkeypatch)
    monkeypatch.setattr(manager, "_server_in_use", lambda folder: True)
    with caplog.at_level(logging.WARNING, logger=manager.__name__):
        make_dm().delete("mt", HY.id)
    assert not model.exists()
    assert tree(server) == before
    assert moved == [model]
    assert cache_clears == []
    (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert str(server) in warning.getMessage()


def test_a_server_folder_that_cannot_be_moved_stays_without_failing_the_delete(
    tmp_path, monkeypatch, make_dm, caplog, cache_clears
):
    model = put_hy(tmp_path)
    server = put_server(tmp_path)
    before = tree(server)
    refuse_to_move(monkeypatch, server)
    with caplog.at_level(logging.WARNING, logger=manager.__name__):
        make_dm().delete("mt", HY.id)
    assert not model.exists()
    assert tree(server) == before
    assert not server.with_name(server.name + ".deleting").exists()
    assert cache_clears == []
    (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warning.exc_info[0] is PermissionError


def test_a_server_folder_without_the_exe_is_not_in_use(tmp_path):
    folder = tmp_path / "llama-server"
    assert not manager._server_in_use(folder)
    folder.mkdir()
    assert not manager._server_in_use(folder)
    assert list(folder.iterdir()) == []


def test_a_server_exe_that_opens_is_not_in_use(tmp_path):
    server = put_server(tmp_path)
    assert not manager._server_in_use(server)
    assert (server / llm_proc._SERVER_NAME).read_bytes() == b""


def test_a_server_exe_that_refuses_a_write_open_is_in_use(tmp_path, monkeypatch):
    server = put_server(tmp_path)
    exe = server / llm_proc._SERVER_NAME
    real = open

    def refuse(path, *args, **kwargs):
        if Path(path) == exe:
            raise PermissionError(13, "in use")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(manager, "open", refuse, raising=False)
    assert manager._server_in_use(server)


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses the rename")
def test_an_open_file_blocks_the_delete_until_it_is_closed(tmp_path, make_dm):
    model = put_hy(tmp_path)
    gguf = model / HY.gguf_file
    with open(gguf, "rb"):
        with pytest.raises(PermissionError):
            make_dm().delete("mt", HY.id)
        assert gguf.is_file()
        assert not model.with_name(model.name + ".deleting").exists()
    make_dm().delete("mt", HY.id)
    assert not model.exists()


@pytest.mark.skipif(os.name != "nt", reason="needs a Windows program image")
def test_a_server_that_is_running_keeps_its_folder(tmp_path, make_dm):
    model = put_hy(tmp_path)
    server = tmp_path / "llama-server"
    server.mkdir()
    exe = server / llm_proc._SERVER_NAME
    base = Path(sys.base_prefix)
    dll = base / f"python{sys.version_info.major}{sys.version_info.minor}.dll"
    if not (base / "python.exe").is_file() or not dll.is_file():
        pytest.skip("no interpreter image to run from the server folder")
    shutil.copy(base / "python.exe", exe)
    shutil.copy(dll, server)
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
        assert manager._server_in_use(server)
        make_dm().delete("mt", HY.id)
        assert not model.exists()
        assert exe.is_file()
    finally:
        proc.kill()
        proc.wait()
    assert wait_until(lambda: not manager._server_in_use(server))


def test_a_leftover_deleting_folder_does_not_block_the_next_delete(tmp_path, make_dm):
    model = put_hy(tmp_path)
    server = put_server(tmp_path)
    stale = [p.with_name(p.name + ".deleting") for p in (model, server)]
    for folder in stale:
        folder.mkdir()
        (folder / "left.bin").write_bytes(b"x")
    make_dm().delete("mt", HY.id)
    for folder in (model, server, *stale):
        assert not folder.exists()
