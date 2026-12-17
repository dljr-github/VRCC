"""Fetching a pinned llama.cpp release build for the llm-family models.

Standard library only, so packaging/fetch_llama_server.py can load this file
by path without importing the app. One build tag is pinned. The SHA-256 values
are the `digest` GitHub reports for each release asset
(`gh release view <tag> -R ggml-org/llama.cpp --json assets`), and match the
hash computed over the real downloads.

Archives are untrusted until verified: they are hashed while downloading,
checked against the pin, extracted with path and size checks into a fresh
directory, and only then moved into place. Nothing in them is executed here.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
import time
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

TAG = "b12171"
_BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/"

# name -> (size in bytes, sha256)
ASSETS: dict[str, tuple[int, str]] = {
    f"llama-{TAG}-bin-win-cpu-x64.zip": (
        24745941,
        "052725c35f092c029465b127a48bc9ba3711b6a7f16580a2e011a13ee3f8839f",
    ),
    f"llama-{TAG}-bin-win-cuda-13.5-x64.zip": (
        170766153,
        "e1e091d516c66fc14b47ba63532f30de66891ea5199cf6d235ff2346ba908d34",
    ),
    "cudart-llama-bin-win-cuda-13.5-x64.zip": (
        426314199,
        "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    ),
}

VARIANTS: dict[str, tuple[str, ...]] = {
    "cpu": (f"llama-{TAG}-bin-win-cpu-x64.zip",),
    "cuda": (
        f"llama-{TAG}-bin-win-cuda-13.5-x64.zip",
        "cudart-llama-bin-win-cuda-13.5-x64.zip",
    ),
}

SERVER_EXE = "llama-server.exe"
# CUDA 13 builds need a driver of at least this major version and a GPU of at
# least this compute capability (CUDA 13 dropped Maxwell, Pascal and Volta).
MIN_DRIVER_MAJOR = 580
MIN_COMPUTE = (7, 5)
# Ceiling on what an archive may expand to; the largest pinned set is ~750 MB.
_MAX_UNPACKED = 3 * 1024**3
_CHUNK = 1024 * 1024
_SCRATCH_PREFIX = "llama-server-install-"
# A server that is still loading its DLLs can hold a folder without delete
# sharing for a moment; Windows then fails the move with WinError 32
# (sharing violation) or 5 (access denied). Retry those briefly; anything
# else is a real refusal and propagates at once.
_IN_USE_WINERRORS = (5, 32)
_REPLACE_RETRY_SECONDS = 5.0
_REPLACE_RETRY_DELAY = 0.1

Progress = Callable[[int, int], None]


def variant_bytes(variant: str) -> int:
    return sum(ASSETS[name][0] for name in VARIANTS[variant])


def cuda_eligible(
    device_count: int, compute: tuple[int, int] | None, driver: str | None
) -> bool:
    if device_count < 1 or compute is None or compute < MIN_COMPUTE:
        return False
    try:
        return int((driver or "").split(".")[0]) >= MIN_DRIVER_MAJOR
    except ValueError:
        return False


def download_verified(name: str, dest: Path, progress: Progress, done: int, total: int) -> None:
    """Stream one pinned asset to ``dest``; raises if size or hash differ."""
    size, digest = ASSETS[name]
    sha = hashlib.sha256()
    got = 0
    with urllib.request.urlopen(_BASE + name, timeout=60) as resp, open(dest, "wb") as out:
        while chunk := resp.read(_CHUNK):
            out.write(chunk)
            sha.update(chunk)
            got += len(chunk)
            if got > size:
                break
            progress(done + got, total)
    if got != size or sha.hexdigest() != digest:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"{name} failed its integrity check; it was discarded")


def safe_extract(archive: Path, dest: Path) -> None:
    """Extract ``archive`` into the existing directory ``dest``.

    Rejects absolute paths, drive letters, ``..`` components, symlinks and an
    expansion past the size ceiling before writing a byte.
    """
    root = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        if sum(i.file_size for i in infos) > _MAX_UNPACKED:
            raise RuntimeError(f"{archive.name} expands past the size limit")
        targets = []
        for info in infos:
            parts = PurePosixPath(info.filename.replace("\\", "/")).parts
            if (
                info.filename.startswith(("/", "\\"))
                or ".." in parts
                or (parts and ":" in parts[0])
                or stat.S_ISLNK(info.external_attr >> 16)
            ):
                raise RuntimeError(f"unsafe path in {archive.name}: {info.filename}")
            target = root.joinpath(*parts)
            if root not in target.parents and target != root:
                raise RuntimeError(f"unsafe path in {archive.name}: {info.filename}")
            targets.append((info, target))
        for info, target in targets:
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, _CHUNK)


def _replace_with_retry(src: Path, dst: Path) -> None:
    """``os.replace`` that rides out a Windows folder-sharing violation.

    While a program inside ``src`` is still loading its DLLs, Windows may
    refuse the move for a moment with WinError 32 or 5. Retry those until the
    short deadline; every other error, and the same error past the deadline,
    is raised unchanged.
    """
    deadline = time.monotonic() + _REPLACE_RETRY_SECONDS
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            if (
                getattr(exc, "winerror", None) not in _IN_USE_WINERRORS
                or time.monotonic() >= deadline
            ):
                raise
            time.sleep(_REPLACE_RETRY_DELAY)


def _swap_in(tree: Path, final: Path, aside: Path) -> None:
    """Move ``tree`` to ``final``, parking an existing install at ``aside`` first.

    A folder with a file held open without delete sharing refuses the first
    move, so nothing is deleted. A running server's program files do not
    refuse it: the old tree then goes to the scratch folder and is deleted
    there as far as the locks allow. If the second move fails, the old install
    is put back. Moves that fail only because a folder is briefly in use are
    retried for a few seconds.
    """
    if not final.exists():
        _replace_with_retry(tree, final)
        return
    _replace_with_retry(final, aside)
    try:
        _replace_with_retry(tree, final)
    except OSError:
        _replace_with_retry(aside, final)
        raise


def install(variant: str, models_dir: Path, progress: Progress) -> Path:
    """Download and unpack ``variant`` into ``<models>/llama-server``.

    Returns the server path. The old install, if any, is replaced only after
    the new tree is complete, and it survives a failed swap.
    """
    final = Path(models_dir) / "llama-server"
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    # An earlier install can leave its scratch folder behind, after a crash or
    # holding the locked files of a server that was running. Only these folders
    # carry the prefix, so the sweep leaves the live llama-server folder and any
    # folder a user keeps there (a llama-server-b6000, say) alone.
    for stale in Path(models_dir).glob(f"{_SCRATCH_PREFIX}*"):
        shutil.rmtree(stale, ignore_errors=True)
    work = Path(tempfile.mkdtemp(prefix=_SCRATCH_PREFIX, dir=models_dir))
    try:
        tree = work / "tree"
        tree.mkdir()
        total = variant_bytes(variant)
        done = 0
        for name in VARIANTS[variant]:
            archive = work / name
            download_verified(name, archive, progress, done, total)
            safe_extract(archive, tree)
            archive.unlink()
            done += ASSETS[name][0]
        if not (tree / SERVER_EXE).is_file():
            raise RuntimeError(f"{SERVER_EXE} is missing from the {variant} build")
        _swap_in(tree, final, work / "old")
        return final / SERVER_EXE
    finally:
        shutil.rmtree(work, ignore_errors=True)
