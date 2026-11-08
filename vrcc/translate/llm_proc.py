"""Finding, starting and reaping the llama.cpp ``llama-server`` child.

Windows ties the child to a kill-on-close job object, so it dies with the app
even when the app is killed without running its exit hooks. Zero Qt.
"""

from __future__ import annotations

import atexit
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import weakref
from pathlib import Path

_SERVER_NAME = "llama-server.exe" if os.name == "nt" else "llama-server"
_job_handle = None


def bundled_dir() -> Path | None:
    """The llama-server folder shipped inside a frozen build, if present."""
    if not getattr(sys, "frozen", False):
        return None
    roots = [Path(sys.executable).resolve().parent]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.insert(0, Path(meipass))
    for root in roots:
        if (root / "llama-server" / _SERVER_NAME).is_file():
            return root / "llama-server"
    return None


def find_servers(configured: str, models_dir: Path) -> list[Path]:
    """Every usable llama-server, best first.

    An explicit path is the only candidate. Otherwise the downloaded build
    leads the bundled one: a download only happens when the bundled CPU build
    is not the right variant for this machine.
    """
    if configured:
        path = Path(configured).expanduser()
        return [path] if path.is_file() else []
    found = []
    downloaded = Path(models_dir) / "llama-server" / _SERVER_NAME
    if downloaded.is_file():
        found.append(downloaded)
    bundled = bundled_dir()
    if bundled is not None:
        found.append(bundled / _SERVER_NAME)
    on_path = shutil.which("llama-server")
    if on_path:
        found.append(Path(on_path))
    return found


def gpu_capable(server: Path) -> bool:
    return any((server.parent / f"ggml-{b}.dll").is_file() for b in ("cuda", "vulkan"))


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _kill_on_close_job():
    """One process-wide job object whose handle closing kills its members."""
    global _job_handle
    if _job_handle is not None:
        return _job_handle
    import ctypes
    from ctypes import wintypes

    class _Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _Io(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in (
            "ReadOps", "WriteOps", "OtherOps",
            "ReadBytes", "WriteBytes", "OtherBytes")]

    class _Extended(ctypes.Structure):
        _fields_ = [
            ("Basic", _Basic), ("Io", _Io),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    handle = k32.CreateJobObjectW(None, None)
    info = _Extended()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not handle or not k32.SetInformationJobObject(
        handle, 9, ctypes.byref(info), ctypes.sizeof(info)
    ):
        raise OSError("could not create the llama-server job object")
    _job_handle = (handle, k32)
    return _job_handle


def _assign_to_job(proc: subprocess.Popen) -> None:
    handle, k32 = _kill_on_close_job()
    if not k32.AssignProcessToJobObject(handle, int(proc._handle)):
        raise OSError("could not add llama-server to the job object")


_live: "weakref.WeakSet[subprocess.Popen]" = weakref.WeakSet()


@atexit.register
def _reap_all() -> None:
    for proc in list(_live):
        stop(proc)


def start(cmd: list[str], log) -> subprocess.Popen:
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        creationflags=flags,
    )
    _live.add(proc)
    if sys.platform == "win32":
        try:
            _assign_to_job(proc)
        except OSError:
            pass  # atexit still reaps on a clean exit
    return proc


def wait_healthy(proc, base_url: str, timeout_s: float) -> None:
    """Block until ``/health`` answers 200 (503 while the model loads).

    Raises ``RuntimeError`` if the process exits first or the deadline passes.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.25)
    raise RuntimeError("llama-server did not become ready in time")


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    _live.discard(proc)


def find_gguf(spec, models_dir: Path) -> Path | None:
    """The model file under ``<models>/mt/<id>``, else under ``<models>/llm``
    where tools/bench_llm_mt.py leaves its download."""
    root = Path(models_dir)
    for folder in (
        root / "mt" / spec.id,
        root / "llm" / spec.repo.replace("/", "--"),
    ):
        path = folder / spec.gguf_file
        if path.is_file():
            return path
    return None
