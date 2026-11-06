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
import weakref
from pathlib import Path

_SERVER_NAME = "llama-server.exe" if os.name == "nt" else "llama-server"
_job_handle = None


def find_server(configured: str, models_dir: Path) -> Path | None:
    """The configured path, else ``<models>/llama-server/``, else ``PATH``."""
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_file() else None
    bundled = Path(models_dir) / "llama-server" / _SERVER_NAME
    if bundled.is_file():
        return bundled
    found = shutil.which("llama-server")
    return Path(found) if found else None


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
