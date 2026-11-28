"""Bounded start-up time and process cleanup for the llama-server child.

The job-object tests run a real child process on Windows; elsewhere they skip.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from vrcc.core.bus import EventBus
from vrcc.core.events import EngineStateChanged
from vrcc.translate import llm_engine, llm_proc
from vrcc.translate.llm_proc import _GPU_HEALTH_TIMEOUT_S

REPO = Path(__file__).resolve().parents[1]
SLEEP = [sys.executable, "-c", "import time; time.sleep(120)"]


class Child:
    def __init__(self):
        self.up = True

    def poll(self):
        return None if self.up else 1

    def terminate(self):
        self.up = False

    kill = terminate

    def wait(self, timeout=None):
        return 0


@pytest.fixture
def cuda_server(tmp_path):
    server = tmp_path / llm_proc._SERVER_NAME
    server.write_bytes(b"")
    (tmp_path / "ggml-cuda.dll").write_bytes(b"")
    return server


def _waits(fail_first):
    calls = []

    def fake_wait(proc, base_url, timeout_s):
        calls.append(timeout_s)
        if len(calls) <= fail_first:
            raise RuntimeError("llama-server did not become ready in time")

    return calls, fake_wait


def test_a_stuck_gpu_start_is_capped_before_the_cpu_retry(
    cuda_server, tmp_path, monkeypatch
):
    calls, fake_wait = _waits(fail_first=1)
    monkeypatch.setattr(llm_proc, "wait_healthy", fake_wait)
    bus = EventBus()
    states = []
    bus.subscribe(EngineStateChanged, states.append)
    running = llm_proc.start_best(
        [cuda_server], tmp_path / "m.gguf", True, bus=bus, channel="mt",
        ctx_size=1, build_cmd=lambda gpu: [], launcher=lambda c, log: Child(),
        health_timeout=llm_engine._HEALTH_TIMEOUT_S,
    )
    assert calls == [_GPU_HEALTH_TIMEOUT_S, llm_engine._HEALTH_TIMEOUT_S]
    assert running.device == "llama.cpp cpu"
    assert [s.state for s in states] == ["fallback_cpu"]


def test_a_guarded_start_skips_the_cpu_retry_and_is_capped(
    cuda_server, tmp_path, monkeypatch
):
    calls, fake_wait = _waits(fail_first=1)
    monkeypatch.setattr(llm_proc, "wait_healthy", fake_wait)
    bus = EventBus()
    states = []
    bus.subscribe(EngineStateChanged, states.append)
    with pytest.raises(RuntimeError, match="did not become ready"):
        llm_proc.start_best(
            [cuda_server], tmp_path / "m.gguf", True, bus=bus, channel="mt",
            ctx_size=1, build_cmd=lambda gpu: [], launcher=lambda c, log: Child(),
            health_timeout=llm_engine._HEALTH_TIMEOUT_S, fail_fast=True,
        )
    assert len(calls) == 1
    assert calls[0] <= llm_proc._GUARDED_START_BOUND_S
    assert not states


def test_a_guarded_start_shares_one_bound_across_server_candidates(
    cuda_server, tmp_path, monkeypatch
):
    clock = [1000.0]
    monkeypatch.setattr(llm_proc.time, "monotonic", lambda: clock[0])
    seen = []

    def slow_wait(proc, base_url, timeout_s):
        seen.append(timeout_s)
        clock[0] += timeout_s
        raise RuntimeError("llama-server did not become ready in time")

    monkeypatch.setattr(llm_proc, "wait_healthy", slow_wait)
    other = tmp_path / "other"
    other.mkdir()
    second = other / llm_proc._SERVER_NAME
    second.write_bytes(b"")
    with pytest.raises(RuntimeError):
        llm_proc.start_best(
            [cuda_server, second], tmp_path / "m.gguf", False, bus=EventBus(),
            channel="mt", ctx_size=1, build_cmd=lambda gpu: [],
            launcher=lambda c, log: Child(),
            health_timeout=llm_engine._HEALTH_TIMEOUT_S, fail_fast=True,
        )
    assert sum(seen) <= llm_proc._GUARDED_START_BOUND_S
    assert len(seen) == 1


def test_an_unguarded_start_keeps_the_cpu_retry(cuda_server, tmp_path, monkeypatch):
    calls, fake_wait = _waits(fail_first=1)
    monkeypatch.setattr(llm_proc, "wait_healthy", fake_wait)
    llm_proc.start_best(
        [cuda_server], tmp_path / "m.gguf", True, bus=EventBus(), channel="mt",
        ctx_size=1, build_cmd=lambda gpu: [], launcher=lambda c, log: Child(),
        health_timeout=llm_engine._HEALTH_TIMEOUT_S, fail_fast=False,
    )
    assert len(calls) == 2


def test_the_worst_case_wait_before_the_proven_engine_is_bounded():
    worst = _GPU_HEALTH_TIMEOUT_S + llm_engine._HEALTH_TIMEOUT_S
    assert worst <= 180


def test_request_timeouts_are_short_and_only_warm_up_is_long():
    from vrcc.stt import qwen3_llama

    assert llm_engine._REQUEST_TIMEOUT_S <= 10
    assert qwen3_llama._REQUEST_TIMEOUT_S <= 15
    assert llm_engine._WARM_UP_TIMEOUT_S > llm_engine._REQUEST_TIMEOUT_S


def test_mt_warm_up_uses_the_long_timeout_then_restores_the_short_one(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from vrcc.core.config import TranslateConfig
    from vrcc.core.languages import get
    from vrcc.translate.registry import MT_MODELS

    eng = llm_engine.LlmTranslateEngine(
        MT_MODELS["hy-mt1.5-1.8b-q4"], Path("."), TranslateConfig(), EventBus()
    )
    seen = []

    def fake_post(url, body, timeout):
        seen.append(timeout)
        return {"choices": [{"message": {"content": "x"}}]}

    monkeypatch.setattr(llm_proc, "post_json", fake_post)
    eng._pool = ThreadPoolExecutor(1)
    eng._base_url = "http://x"
    eng.warm_up()
    eng.translate("hi", get("English"), [get("Japanese")])
    eng._pool.shutdown()
    assert seen == [llm_engine._WARM_UP_TIMEOUT_S, llm_engine._REQUEST_TIMEOUT_S]


def test_the_child_is_started_without_a_console_window(monkeypatch):
    seen = {}

    def fake_popen(cmd, **kwargs):
        seen.update(kwargs)
        return Child()

    monkeypatch.setattr(llm_proc.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(llm_proc, "_assign_to_job", lambda p: None)
    monkeypatch.setattr(llm_proc.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    child = llm_proc.start(["x"], None)
    llm_proc._live.discard(child)
    assert seen["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)


def test_a_failed_job_assignment_is_logged_not_fatal(monkeypatch, caplog):
    monkeypatch.setattr(llm_proc.subprocess, "Popen", lambda cmd, **kw: Child())
    monkeypatch.setattr(llm_proc.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)

    def refuse(proc):
        raise OSError("already in a job")

    monkeypatch.setattr(llm_proc, "_assign_to_job", refuse)
    with caplog.at_level("WARNING", logger="vrcc.translate.llm_proc"):
        child = llm_proc.start(["x"], None)
    llm_proc._live.discard(child)
    assert "already in a job" in caplog.text


def test_stop_escalates_to_kill_when_terminate_is_ignored():
    class Stubborn(Child):
        def __init__(self):
            super().__init__()
            self.killed = False
            self.waits = 0

        def terminate(self):
            pass

        def kill(self):
            self.killed = True
            self.up = False

        def wait(self, timeout=None):
            self.waits += 1
            if self.up:
                raise subprocess.TimeoutExpired("x", timeout)

    proc = Stubborn()
    llm_proc._live.add(proc)
    llm_proc.stop(proc)
    assert proc.killed and proc not in llm_proc._live


def _alive(pid: int) -> bool:
    import ctypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    handle = k32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return False
    try:
        return k32.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 0x102
    finally:
        k32.CloseHandle(ctypes.c_void_p(handle))


def _wait_dead(pid: int, seconds: float = 10.0) -> bool:
    import time

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.1)
    return False


windows_only = pytest.mark.skipif(sys.platform != "win32", reason="job objects")


@windows_only
def test_stop_ends_a_real_child_and_forgets_it():
    proc = llm_proc.start(SLEEP, subprocess.DEVNULL)
    assert _alive(proc.pid)
    llm_proc.stop(proc)
    assert _wait_dead(proc.pid)
    assert proc not in llm_proc._live


@windows_only
def test_the_child_dies_when_the_app_is_killed_without_running_exit_hooks():
    script = textwrap.dedent(
        f"""
        import os, subprocess, sys
        from vrcc.translate import llm_proc
        proc = llm_proc.start({SLEEP!r}, subprocess.DEVNULL)
        print(proc.pid, flush=True)
        os._exit(0)
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", script], cwd=REPO, capture_output=True,
        text=True, timeout=60,
    )
    pid = int(out.stdout.strip().splitlines()[-1])
    assert _wait_dead(pid), out.stderr
