"""Finding, starting and reaping the llama.cpp ``llama-server`` child.

Windows ties the child to a kill-on-close job object, so it dies with the app
even when the app is killed without running its exit hooks. Zero Qt.
"""

from __future__ import annotations

import atexit
import functools
import http.client
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from vrcc.core.events import EngineStateChanged

logger = logging.getLogger("vrcc.translate.llm_proc")

_SERVER_NAME = "llama-server.exe" if os.name == "nt" else "llama-server"
_job_handle = None
# A GPU start that has not answered /health by now is stuck, not loading: the
# weights are on local disk, and the kernel compile happens on the first
# request. The CPU retry then gets the engine's full timeout.
_GPU_HEALTH_TIMEOUT_S = 60.0
# The whole start, every server candidate included, when a backup engine is
# ready to take over. A warm load takes 1.2 to 1.8 s (benchmarks/QWEN3_ASR.md);
# a cold read of the 2.2 GB Qwen3-ASR file from a hard disk at 80 MB/s takes
# about 28 s. 45 s covers that and returns control long before the 3 minutes a
# broken GPU start plus its CPU retry can hold the app.
_GUARDED_START_BOUND_S = 45.0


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


@functools.lru_cache(maxsize=1)
def _on_path() -> str | None:
    """``which`` is a PATH x PATHEXT stat scan on Windows, too slow to repeat
    on every Models-window render. Call :func:`clear_server_cache` after an
    install, a delete or a change of the configured path."""
    return shutil.which("llama-server")


def clear_server_cache() -> None:
    _on_path.cache_clear()


def clean_server_path(text: str) -> str:
    """The setting without padding or the quotes Explorer's "Copy as path" adds."""
    return text.strip().strip('"').strip()


def find_servers(configured: str, models_dir: Path) -> list[Path]:
    """Every usable llama-server, best first.

    An explicit path is the only candidate. It is cleaned first, so callers can
    pass the raw setting. Otherwise the downloaded build leads the bundled one:
    a download only happens when the bundled CPU build is not the right variant
    for this machine.
    """
    configured = clean_server_path(configured)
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
    on_path = _on_path()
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


def _child_env() -> dict[str, str] | None:
    """The environment for the server child, or None to inherit ours.

    The bundled server's DLLs import the VC++ runtime, which PyInstaller keeps
    at the top of the bundle folder, where the child does not look. PATH is
    searched last, so the server's own DLLs still win.
    """
    meipass = getattr(sys, "_MEIPASS", None)
    if not (getattr(sys, "frozen", False) and meipass):
        return None
    path = meipass + os.pathsep + os.environ.get("PATH", "")
    return {**os.environ, "PATH": path}


def start(cmd: list[str], log) -> subprocess.Popen:
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        creationflags=flags, env=_child_env(),
    )
    _live.add(proc)
    if sys.platform == "win32":
        try:
            _assign_to_job(proc)
        except OSError as exc:
            # atexit still reaps on a clean exit; only a hard kill leaks it.
            logger.warning("llama-server is not tied to this app's lifetime: %s", exc)
    return proc


# The server listens on loopback only, so a proxy cannot reach it. The default
# opener would route these calls through HTTP_PROXY or the Windows system
# proxy, and every health poll would fail until the load timed out.
_LOOPBACK = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def is_timeout(exc: BaseException) -> bool:
    """Whether ``exc`` is a request that ran out of time, which a busy server
    also produces."""
    if isinstance(exc, urllib.error.URLError):
        exc = exc.reason
    return isinstance(exc, (TimeoutError, socket.timeout))


def is_server_failure(exc: BaseException) -> bool:
    """Whether ``exc`` from a request means the server is gone or stuck, as
    opposed to the server refusing one bad request (a 4xx)."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code >= 500
    return isinstance(exc, (OSError, TimeoutError, http.client.HTTPException))


def post_json(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with _LOOPBACK.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(url: str, timeout: float) -> dict:
    with _LOOPBACK.open(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_healthy(proc, base_url: str, timeout_s: float) -> None:
    """Block until ``/health`` answers 200 (503 while the model loads).

    Polls every 50 ms for the first 3 s, where a warm start answers, then every
    250 ms. Raises ``RuntimeError`` if the process exits first or the deadline
    passes.
    """
    start = time.monotonic()
    deadline = start + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}")
        try:
            get_json(f"{base_url}/health", 2)
            return
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(0.05 if time.monotonic() - start < 3.0 else 0.25)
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


def gguf_dirs(spec, models_dir: Path) -> list[Path]:
    """Where a GGUF translation model may live: its own folder, then the one
    tools/bench_llm_mt.py leaves its download in."""
    root = Path(models_dir)
    return [root / "mt" / spec.id, root / "llm" / spec.repo.replace("/", "--")]


def find_gguf(spec, models_dir: Path) -> Path | None:
    for folder in gguf_dirs(spec, models_dir):
        path = folder / spec.gguf_file
        if path.is_file():
            return path
    return None


@dataclass
class Running:
    proc: subprocess.Popen
    base_url: str
    device: str


def _log_tail(log) -> str:
    try:
        log.seek(0)
        lines = log.read().decode("utf-8", "replace").strip().splitlines()
    except (OSError, ValueError):
        return ""
    return lines[-1][:300] if lines else ""


def _start_once(
    server: Path, model: Path, gpu: bool, *, ctx_size: int,
    build_cmd: Callable[[bool], list[str]], launcher, probe, health_timeout: float,
    device_index: int = 0,
) -> Running:
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        str(server), "-m", str(model),
        "--host", "127.0.0.1", "--port", str(port), "--no-webui",
        "--ctx-size", str(ctx_size), "--n-gpu-layers", "99" if gpu else "0",
        *build_cmd(gpu),
    ]
    if not gpu and gpu_capable(server):
        cmd += ["--device", "none"]
    elif gpu and (server.parent / "ggml-cuda.dll").is_file():
        # llama.cpp spreads layers over every CUDA card unless told which one.
        cmd += ["--device", f"CUDA{device_index}"]
    with tempfile.TemporaryFile() as log:
        try:
            proc = launcher(cmd, log)
        except OSError as exc:
            raise RuntimeError(f"llama-server could not be started: {exc}") from exc
        try:
            wait_healthy(proc, base_url, health_timeout)
            if probe is not None:
                probe(base_url)
        except Exception as exc:
            detail = _log_tail(log)
            stop(proc)
            raise RuntimeError(f"{exc}{': ' + detail if detail else ''}") from exc
    return Running(proc, base_url, "llama.cpp gpu" if gpu else "llama.cpp cpu")


def _start_server(
    server: Path, model: Path, want_gpu: bool, bus, channel: str,
    cpu_retry: bool = True, **kwargs,
):
    gpu = want_gpu and gpu_capable(server)
    first = dict(kwargs)
    if gpu:
        first["health_timeout"] = min(first["health_timeout"], _GPU_HEALTH_TIMEOUT_S)
    try:
        return _start_once(server, model, gpu, **first)
    except RuntimeError as exc:
        if not gpu or not cpu_retry:
            raise
        bus.publish(EngineStateChanged(channel, "fallback_cpu", str(exc)))
        return _start_once(server, model, False, **kwargs)


def start_best(
    servers: list[Path], model: Path, want_gpu: bool, *, bus, channel: str,
    ctx_size: int, build_cmd: Callable[[bool], list[str]], launcher=start,
    probe: Callable[[str], None] | None = None, health_timeout: float = 300.0,
    device_index: int = 0, fail_fast: bool = False,
) -> Running:
    """Start the first of ``servers`` that comes up healthy.

    A GPU-capable build is tried on the GPU first and retried once on the CPU,
    publishing ``fallback_cpu`` on ``channel``. A CUDA build runs on card
    ``device_index``. With ``fail_fast`` a backup engine is waiting, so there
    is no CPU retry and the whole start gets ``_GUARDED_START_BOUND_S``. ``build_cmd(gpu)`` supplies the engine-specific flags and
    ``probe(base_url)`` runs once the server is healthy. Raises the last
    server's ``RuntimeError``.
    """
    failure = RuntimeError("llama-server did not become ready in time")
    deadline = time.monotonic() + _GUARDED_START_BOUND_S
    for server in servers:
        timeout = health_timeout
        if fail_fast:
            timeout = min(timeout, deadline - time.monotonic())
            if timeout <= 0:
                break
        try:
            return _start_server(
                server, model, want_gpu, bus, channel, cpu_retry=not fail_fast,
                ctx_size=ctx_size, build_cmd=build_cmd, launcher=launcher,
                probe=probe, health_timeout=timeout, device_index=device_index,
            )
        except RuntimeError as exc:
            failure = exc
            logger.warning("llama-server %s failed: %s", server, exc)
    raise failure
