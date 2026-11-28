"""Qwen3LlamaEngine lifecycle against a stand-in llama-server: start, device
choice, failure reporting, unload and coexistence."""

from __future__ import annotations

import pytest

from tests.qwen3_fakes import (
    MARKER, SPEC, SPEECH, FakeProc, FakeServer, Harness, make, models, prompt_of,
    reply,
)
from vrcc.core.bus import EventBus
from vrcc.core.config import SttConfig
from vrcc.core.events import EngineStateChanged
from vrcc.stt import qwen3_llama
from vrcc.stt.qwen3_llama import Qwen3LlamaEngine


def test_load_publishes_loading_then_ready_and_builds_a_cpu_command(models):
    h = Harness(models, lambda b: reply("language English<asr_text>x"))
    h.engine.load()
    try:
        assert h.states == ["loading", "ready"]
        assert h.events[-1].detail == "llama.cpp cpu"
        cmd = h.fake.cmd
        assert cmd[cmd.index("--n-gpu-layers") + 1] == "0"
        assert "--no-mmproj-offload" in cmd
        assert cmd[cmd.index("-m") + 1].endswith(SPEC.files[0][0])
        assert cmd[cmd.index("--mmproj") + 1].endswith(SPEC.files[1][0])
        assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
        assert cmd[cmd.index("--parallel") + 1] == "1"
    finally:
        h.engine.unload()


def test_cpu_threads_reach_the_server(models):
    h = Harness(models, lambda b: reply("language English<asr_text>x"), cpu_threads=6)
    h.engine.load()
    try:
        assert h.fake.cmd[h.fake.cmd.index("--threads") + 1] == "6"
    finally:
        h.engine.unload()


def test_gpu_build_on_a_cuda_device_offloads_everything(models, monkeypatch):
    monkeypatch.setattr(qwen3_llama, "resolved_device", lambda *a, **k: "cuda")
    (models[0] / "ggml-cuda.dll").write_bytes(b"")
    h = Harness(models, lambda b: reply("language English<asr_text>x"))
    h.engine.load()
    try:
        assert h.fake.cmd[h.fake.cmd.index("--n-gpu-layers") + 1] == "99"
        assert "--no-mmproj-offload" not in h.fake.cmd
        assert h.events[-1].detail == "llama.cpp gpu"
    finally:
        h.engine.unload()


def test_a_cpu_only_build_on_a_cuda_device_runs_on_the_cpu(models, monkeypatch):
    monkeypatch.setattr(qwen3_llama, "resolved_device", lambda *a, **k: "cuda")
    h = Harness(models, lambda b: reply("language English<asr_text>x"))
    h.engine.load()
    try:
        assert h.events[-1].detail == "llama.cpp cpu"
    finally:
        h.engine.unload()


def test_a_failed_gpu_start_falls_back_to_the_cpu_once(models, monkeypatch):
    monkeypatch.setattr(qwen3_llama, "resolved_device", lambda *a, **k: "cuda")
    (models[0] / "ggml-cuda.dll").write_bytes(b"")
    h = Harness(models, lambda b: reply("language English<asr_text>x"))
    real = h.fake.launch
    starts = []

    def flaky(cmd, log):
        starts.append(cmd)
        if len(starts) == 1:
            proc = real(cmd, log)
            proc.terminate()
            return proc
        return real(cmd, log)

    h.engine._launcher = flaky
    h.engine.load()
    try:
        assert h.states == ["loading", "fallback_cpu", "ready"]
        assert starts[1][starts[1].index("--n-gpu-layers") + 1] == "0"
    finally:
        h.engine.unload()


def test_a_failed_gpu_start_with_a_backup_does_not_retry_on_the_cpu(
    models, monkeypatch
):
    monkeypatch.setattr(qwen3_llama, "resolved_device", lambda *a, **k: "cuda")
    (models[0] / "ggml-cuda.dll").write_bytes(b"")
    h = Harness(models, lambda b: reply("language English<asr_text>x"))
    real = h.fake.launch
    starts = []

    def dies(cmd, log):
        starts.append(cmd)
        proc = real(cmd, log)
        proc.terminate()
        return proc

    h.engine._launcher = dies
    h.engine.fail_fast = True
    with pytest.raises(RuntimeError):
        h.engine.load()
    assert len(starts) == 1
    assert h.states == ["loading", "failed"]


def test_missing_binary_publishes_failed_and_raises(models, monkeypatch):
    monkeypatch.setenv("PATH", "")
    root, folder, _ = models
    fake = FakeServer(lambda b: {})
    bus = EventBus()
    events = []
    bus.subscribe(EngineStateChanged, events.append)
    engine = Qwen3LlamaEngine(
        SttConfig(device="cpu"), SPEC, folder, bus, root, "", launcher=fake.launch
    )
    with pytest.raises(RuntimeError, match="llama-server was not found"):
        engine.load()
    assert [e.state for e in events] == ["loading", "failed"]
    assert fake.cmd == []


def test_missing_model_file_publishes_failed(models):
    h = Harness(models, lambda b: {})
    (h.folder / SPEC.files[1][0]).unlink()
    with pytest.raises(RuntimeError, match="Models window"):
        h.engine.load()
    assert h.states == ["loading", "failed"]


def test_a_truncated_model_file_is_refused(models):
    h = Harness(models, lambda b: {})
    with open(h.folder / SPEC.files[0][0], "wb") as fh:
        fh.truncate(SPEC.files[0][1] - 1)
    with pytest.raises(RuntimeError, match="incomplete"):
        h.engine.load()


def test_a_server_that_exits_while_loading_is_reported(models):
    h = Harness(models, lambda b: {})

    def dies(cmd, log):
        log.write(b"error: audio input not supported\n")
        proc = FakeProc(h.fake)
        proc.alive = False
        proc.returncode = 3
        return proc

    h.engine._launcher = dies
    with pytest.raises(RuntimeError, match="exited with code 3.*not supported"):
        h.engine.load()
    assert h.states[-1] == "failed"


def test_a_server_without_audio_input_is_refused(models):
    h = Harness(models, lambda b: {})
    h.fake._handler.do_GET = lambda self: self._send({})
    with pytest.raises(RuntimeError, match="media marker"):
        h.engine.load()


def test_unload_kills_the_server_and_transcribe_then_refuses(models):
    h = make(models, lambda b: reply("language English<asr_text>x"))
    proc = h.engine._proc
    h.engine.unload()
    assert proc.alive is False
    with pytest.raises(RuntimeError, match="before a successful load"):
        h.engine.transcribe(SPEECH)
    h.engine.unload()


def test_transcribe_before_load_raises(models):
    h = Harness(models, lambda b: {})
    with pytest.raises(RuntimeError, match="before a successful load"):
        h.engine.transcribe(SPEECH)


def test_warm_up_decodes_real_audio_and_ignores_the_answer(models):
    h = make(models, lambda b: reply("language None<asr_text>", header=False))
    try:
        h.engine.warm_up()
        (req,) = h.fake.requests
        assert MARKER in prompt_of(req)
    finally:
        h.engine.unload()


def test_two_engines_run_side_by_side_and_unload_independently(models):
    first = make(models, lambda b: reply("language English<asr_text>one"))
    second = make(models, lambda b: reply("language English<asr_text>two"))
    try:
        assert first.engine._base_url != second.engine._base_url
        first.engine.unload()
        assert second.engine.transcribe(SPEECH).text == "two"
    finally:
        first.engine.unload()
        second.engine.unload()


