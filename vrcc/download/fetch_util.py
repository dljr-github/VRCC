"""Helpers the download manager shares: the Hugging Face mirror fallback,
staged installs, file verification and tree removal.

Every download lands in a ``<name>.partial`` sibling and is moved into place
only once it is whole, so a path the app treats as installed never holds a
half-written model. Deleting renames the folder to a unique ``.deleting`` name
first, so a leftover that Windows will not remove cannot block the next delete.
"""

from __future__ import annotations

import contextlib
import glob
import hashlib
import logging
import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import Callable, TypeVar

import huggingface_hub

HF_MIRROR = "https://hf-mirror.com"
_CHUNK = 1024 * 1024
_log = logging.getLogger(__name__)
_T = TypeVar("_T")


class DownloadCancelled(Exception):
    """The user stopped a download. Whatever was in flight is still in a
    ``.partial`` folder, which nothing treats as installed."""


class CancelFlag:
    """Set from the GUI thread, checked by the worker between files and at each
    progress step inside one."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def set(self) -> None:
        self._event.set()

    def clear(self) -> None:
        self._event.clear()

    def is_set(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise DownloadCancelled("The download was cancelled.")


@contextlib.contextmanager
def hf_endpoint(url: str):
    """Point every huggingface_hub download route at ``url`` for the
    duration of the block, then restore the prior state exactly.

    ``download_model`` calls ``snapshot_download`` internally with no
    ``endpoint`` argument, so it reads ``huggingface_hub.constants.ENDPOINT``
    at call time; overriding that constant (plus the env var some code paths
    re-read) redirects both callers with one mechanism.
    """
    prior_env = os.environ.get("HF_ENDPOINT")
    prior_const = huggingface_hub.constants.ENDPOINT
    os.environ["HF_ENDPOINT"] = url
    huggingface_hub.constants.ENDPOINT = url
    try:
        yield
    finally:
        if prior_env is None:
            os.environ.pop("HF_ENDPOINT", None)
        else:
            os.environ["HF_ENDPOINT"] = prior_env
        huggingface_hub.constants.ENDPOINT = prior_const


def with_mirror_fallback(primary: Callable[[], _T], *, allow_mirror: bool = True) -> _T:
    """Run ``primary``; on failure retry once against the hf-mirror.com
    endpoint (skipped if that mirror is already active, so a mirror failure
    doesn't retry itself). A retry failure chains from the original error so
    the caller's dialog still shows a real cause.

    ``allow_mirror=False`` is for a file a native process will load that is not
    checked against a pinned hash: the mirror is a third party, so its copy is
    never fetched for it.
    """
    try:
        return primary()
    except Exception as primary_err:
        if (
            was_cancelled(primary_err)
            or not allow_mirror
            or huggingface_hub.constants.ENDPOINT == HF_MIRROR
        ):
            raise
        _log.info("Primary download failed, retrying via hf-mirror.com: %s", primary_err)
        try:
            with hf_endpoint(HF_MIRROR):
                return primary()
        except Exception as mirror_err:
            raise mirror_err from primary_err


def was_cancelled(exc: BaseException | None) -> bool:
    """Whether ``exc`` is a cancel, or was raised while handling or because of
    one (a library may wrap what a progress callback raised)."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, DownloadCancelled):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


def verify_file(path: Path, size: int, sha256: str) -> None:
    """Raise unless ``path`` has the pinned size and SHA-256 (a zero size or an
    empty digest is not checked)."""
    try:
        got = path.stat().st_size
    except OSError as exc:
        raise RuntimeError(f"{path.name} was not downloaded") from exc
    if size and got != size:
        raise RuntimeError(f"{path.name} has the wrong size ({got} of {size} bytes)")
    if not sha256:
        return
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        raise RuntimeError(f"{path.name} failed its integrity check")


def stage_dir(target: Path) -> Path:
    return target.with_name(target.name + ".partial")


def commit_staged(stage: Path, target: Path) -> None:
    """Move a finished ``stage`` onto ``target``, replacing what was there."""
    if target.exists():
        remove_tree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, target)


def sweep_deleting(parent: Path, stem: str = "*") -> None:
    """Remove ``.deleting`` leftovers in ``parent``, best effort."""
    for stale in Path(parent).glob(f"{stem}.deleting"):
        shutil.rmtree(stale, ignore_errors=True)
    for stale in Path(parent).glob(f"{stem}.*.deleting"):
        shutil.rmtree(stale, ignore_errors=True)


def remove_tree(path: Path) -> None:
    """Delete ``path``, or raise and leave it whole.

    A folder holding a file another program has open without delete sharing (a
    data file under a virus scan, a model some program keeps open) refuses the
    rename, so this raises PermissionError with nothing removed where
    ``shutil.rmtree`` would fail half way. A running program's own files do not
    block the rename, which is why the manager asks ``_server_in_use`` first.
    The doomed name is unique, so a leftover that could not be deleted earlier
    cannot make the rename fail; leftovers are cleared here and at startup.
    """
    sweep_deleting(path.parent, glob.escape(path.name))
    doomed = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.deleting")
    os.replace(path, doomed)
    shutil.rmtree(doomed, ignore_errors=True)
