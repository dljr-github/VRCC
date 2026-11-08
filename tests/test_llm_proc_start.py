"""The environment llm_proc.start hands the llama-server child. A frozen build
puts its own folder on PATH, where PyInstaller keeps the VC++ runtime the server
imports. No process is started."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from vrcc.translate import llm_proc

CMD = ["llama-server.exe", "--port", "8080"]
LOG = object()


class FakeChild:
    _handle = 0

    def poll(self):
        return 0


@pytest.fixture
def spawned(monkeypatch):
    """One dict per Popen call start() makes: the command plus its keywords."""
    calls = []
    children = []

    def fake_popen(cmd, **kwargs):
        calls.append({"cmd": cmd, **kwargs})
        children.append(FakeChild())
        return children[-1]

    monkeypatch.setattr(llm_proc.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(llm_proc, "_assign_to_job", lambda proc: None)
    yield calls
    for child in children:
        llm_proc._live.discard(child)


def test_an_unfrozen_run_inherits_the_environment(spawned, monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    llm_proc.start(CMD, LOG)
    assert spawned[0]["env"] is None


def test_a_bundle_folder_alone_does_not_count_as_frozen(
    spawned, monkeypatch, tmp_path
):
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    llm_proc.start(CMD, LOG)
    assert spawned[0]["env"] is None


def test_a_frozen_build_puts_its_folder_first_on_path(spawned, monkeypatch, tmp_path):
    original = os.pathsep.join(["alpha", "beta"])
    monkeypatch.setenv("PATH", original)
    monkeypatch.setenv("VRCC_TEST_MARKER", "kept")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    llm_proc.start(CMD, LOG)
    env = spawned[0]["env"]
    assert env["PATH"].startswith(str(tmp_path) + os.pathsep)
    assert env["PATH"].endswith(original)
    assert env["VRCC_TEST_MARKER"] == "kept"
    assert os.environ["PATH"] == original


def test_a_frozen_run_without_a_bundle_folder_inherits_the_environment(
    spawned, monkeypatch
):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    llm_proc.start(CMD, LOG)
    assert spawned[0]["env"] is None


@pytest.mark.parametrize("frozen", [False, True], ids=["unfrozen", "frozen"])
def test_the_other_popen_arguments_are_unchanged(
    spawned, monkeypatch, tmp_path, frozen
):
    if frozen:
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    else:
        monkeypatch.delattr(sys, "frozen", raising=False)
    llm_proc.start(CMD, LOG)
    call = spawned[0]
    assert call["cmd"] == CMD
    assert call["stdout"] is LOG
    assert call["stderr"] == subprocess.STDOUT
    assert call["stdin"] == subprocess.DEVNULL
    no_window = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    assert call["creationflags"] == no_window
