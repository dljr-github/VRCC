"""Download, presence-check and delete STT/MT model files.

Lays models out as ``<models_dir>/{mt,whisper}/<id>`` (``whisper/`` holds
every voice model -- the directory name is historical, the ONNX exports land
there too), delegating to ``snapshot_download`` (MT + onnx-asr) /
``download_model`` (faster-whisper) / a plain archive fetch (specs carrying an
``archive_url``) and reporting :class:`DownloadProgress` on the bus. Downloader
errors propagate.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Callable, TypeVar

import huggingface_hub
from faster_whisper import download_model
from huggingface_hub import snapshot_download
from huggingface_hub.utils import tqdm as _HfTqdm

from vrcc.core.bus import EventBus
from vrcc.core.events import DownloadProgress
from vrcc.stt.registry import WHISPER_MODELS, WhisperSpec
from vrcc.translate import llm_proc, llm_release
from vrcc.translate.llm_proc import (
    clean_server_path, clear_server_cache, find_gguf, find_servers, gguf_dirs,
    gpu_capable,
)
from vrcc.translate.registry import MT_MODELS, MtModelSpec

_MODEL_BIN = "model.bin"
_KINDS = ("mt", "whisper")
_HF_MIRROR = "https://hf-mirror.com"
# Connect/read timeout for the archive fetch. Generous: this is a multi-hundred
# MB download over whatever connection the user has, and the read timeout
# applies per chunk, not to the whole transfer.
_ARCHIVE_TIMEOUT_S = 60
# Coalesce archive progress to this granularity (see _ProgressReader).
_PROGRESS_STEP_BYTES = 1024 * 1024

_log = logging.getLogger(__name__)
_T = TypeVar("_T")


def _cuda_eligible() -> bool:
    """A build is only worth fetching for a card the engines will run it on."""
    from vrcc.core import hardware

    return llm_release.cuda_eligible(
        1 if hardware.can_run_cuda() else 0,
        hardware.compute_capability(0),
        hardware.driver_version(),
    )


@contextlib.contextmanager
def _hf_endpoint(url: str):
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


def _with_mirror_fallback(primary: Callable[[], _T]) -> _T:
    """Run ``primary``; on failure retry once against the hf-mirror.com
    endpoint (skipped if that mirror is already active, so a mirror failure
    doesn't retry itself). A retry failure chains from the original error so
    the caller's dialog still shows a real cause."""
    try:
        return primary()
    except Exception as primary_err:
        if huggingface_hub.constants.ENDPOINT == _HF_MIRROR:
            raise
        _log.info("Primary download failed, retrying via hf-mirror.com: %s", primary_err)
        try:
            with _hf_endpoint(_HF_MIRROR):
                return primary()
        except Exception as mirror_err:
            raise mirror_err from primary_err


def _required_files(spec: WhisperSpec) -> list[str]:
    """The exact files ``spec`` needs to load offline.

    Triple duty: the snapshot allow_patterns (so nothing else is fetched), the
    archive member allow-list, and the "is it downloaded?" completeness check.
    Layouts differ per backend, so this must branch rather than assume the
    transducer shape -- a spec whose files it gets wrong downloads the wrong
    set and then reports as never-downloaded forever.
    """
    suffix = f".{spec.quantization}" if spec.quantization else ""
    if spec.backend == "sensevoice":
        return [f"model{suffix}.onnx", "tokens.txt"]
    # onnx_asr: the NeMo transducer exports split into encoder + decoder_joint.
    return [
        "config.json",
        "vocab.txt",
        f"encoder-model{suffix}.onnx",
        f"decoder_joint-model{suffix}.onnx",
    ]


def _remove_tree(path: Path) -> None:
    """Delete ``path``, or raise and leave it whole.

    A folder holding a file another program has open without delete sharing (a
    data file under a virus scan, a model some program keeps open) refuses the
    rename, so this raises PermissionError with nothing removed where
    ``shutil.rmtree`` would fail half way. A running program's own files do not
    block the rename, which is why ``_prune_llm_server`` asks ``_server_in_use``
    first. A ``.deleting`` folder from an earlier attempt is cleared first.
    """
    doomed = path.with_name(path.name + ".deleting")
    shutil.rmtree(doomed, ignore_errors=True)
    os.replace(path, doomed)
    shutil.rmtree(doomed, ignore_errors=True)


def _server_in_use(server: Path) -> bool:
    """Whether a program runs from ``server``: its image refuses a write open."""
    exe = server / llm_proc._SERVER_NAME
    if not exe.is_file():
        return False
    try:
        open(exe, "ab").close()
    except OSError:
        return True
    return False


class _ProgressReader:
    """Read-only file wrapper that publishes :class:`DownloadProgress` as bytes
    go by.

    ``tarfile``'s stream mode only ever calls ``read()`` on the object it is
    given, so that is the one method that has to work; the byte counter lives
    here because a streamed response has no reliable position of its own.
    Updates are coalesced to :data:`_PROGRESS_STEP_BYTES` -- tarfile reads in
    small blocks, and publishing every one of them would put tens of thousands
    of events on the bus for a single download.
    """

    def __init__(self, stream, bus: EventBus, model_id: str, total: int) -> None:
        self._stream = stream
        self._bus = bus
        self._model_id = model_id
        self._total = total
        self._seen = 0
        self._published = 0

    def read(self, size: int = -1) -> bytes:
        chunk = self._stream.read(size)
        if chunk:
            self._seen += len(chunk)
            crossed = self._seen - self._published >= _PROGRESS_STEP_BYTES
            if self._total and (crossed or self._seen >= self._total):
                self._published = self._seen
                self._bus.publish(
                    DownloadProgress(self._model_id, self._seen, self._total)
                )
        return chunk

    def close(self) -> None:
        self._stream.close()


class DownloadManager:
    def __init__(
        self,
        models_dir: Path,
        bus: EventBus,
        llm_server_hint: Callable[[], str] = lambda: "",
        cuda_probe: Callable[[], bool] | None = None,
    ) -> None:
        self._models_dir = Path(models_dir)
        self._bus = bus
        # The configured llama-server path, read live so a Settings edit counts.
        self._llm_server_hint = llm_server_hint
        self._cuda_probe = cuda_probe or _cuda_eligible

    # -- paths -------------------------------------------------------------

    @property
    def models_dir(self) -> Path:
        return self._models_dir

    def mt_model_dir(self, spec: MtModelSpec) -> Path:
        return self._models_dir / "mt" / spec.id

    def whisper_model_dir(self, model_id: str) -> Path:
        return self._models_dir / "whisper" / model_id

    # -- presence checks ---------------------------------------------------

    def is_mt_downloaded(self, spec: MtModelSpec) -> bool:
        if spec.uses_llama_server:
            return (
                find_gguf(spec, self._models_dir) is not None
                and self._llm_server_present()
            )
        d = self.mt_model_dir(spec)
        return (d / _MODEL_BIN).is_file() and (d / spec.spm_file).is_file()

    def _llm_server_present(self) -> bool:
        """A usable llama-server exists. On a machine that qualifies for the
        CUDA build, one without a GPU backend (the bundled CPU build) does not
        count, so the row offers the download that makes the card useful."""
        hint = clean_server_path(self._llm_server_hint())
        servers = find_servers(hint, self._models_dir)
        if hint or not servers:
            return bool(servers)
        return not self._cuda_probe() or any(gpu_capable(p) for p in servers)

    def is_whisper_downloaded(self, model_id: str) -> bool:
        d = self.whisper_model_dir(model_id)
        spec = WHISPER_MODELS.get(model_id)
        if spec is not None and spec.uses_llama_server:
            return not spec.missing_files(d) and self._llm_server_present()
        if spec is not None and spec.backend != "whisper":
            return all((d / name).is_file() for name in _required_files(spec))
        return (d / _MODEL_BIN).is_file()

    # -- downloads ---------------------------------------------------------

    def ensure_mt(self, spec: MtModelSpec) -> Path:
        """Download the MT model unless already present.

        Publishes a stream of :class:`DownloadProgress` and one terminal
        ``done=True``. Returns the model dir; ``snapshot_download`` exceptions
        propagate.
        """
        target = self.mt_model_dir(spec)
        if self.is_mt_downloaded(spec):
            self._publish_done(spec.id)
            return target

        if spec.uses_llama_server:
            self._require_usable_hint()
            if find_gguf(spec, self._models_dir) is None:
                self._fetch_gguf(spec, target)
            self._ensure_llm_server(spec.id)
            self._publish_done(spec.id)
            return target
        # Full-repo download (no allow_patterns): CT2 repos vary in filenames,
        # so an over-narrow pattern is riskier than a few extra kB.
        _with_mirror_fallback(
            lambda: snapshot_download(
                repo_id=spec.repo,
                local_dir=str(target),
                tqdm_class=self._progress_tqdm(spec.id),
            )
        )
        self._publish_done(spec.id)
        return target

    def ensure_whisper(self, model_id: str) -> Path:
        """Download the voice model unless already present.

        Qwen3-ASR (llama.cpp) fetches its two pinned GGUF files, then the
        llama-server build unless the app already has a usable one. Specs
        carrying an ``archive_url`` (SenseVoice) fetch and unpack that
        archive; onnx-asr models (Parakeet) come from their HF repo via
        ``snapshot_download`` (with byte progress, restricted to the files
        onnx-asr needs); faster-whisper models via ``download_model`` (no
        byte-level progress hook, so only the terminal ``done=True`` is
        published). Returns the model dir; downloader exceptions propagate.
        """
        target = self.whisper_model_dir(model_id)
        if self.is_whisper_downloaded(model_id):
            self._publish_done(model_id)
            return target

        spec = WHISPER_MODELS.get(model_id)
        if spec is not None and spec.uses_llama_server:
            self._require_usable_hint()
            self._fetch_qwen3(spec, target)
            self._ensure_llm_server(model_id)
        elif spec is not None and spec.archive_url:
            self._download_archive(spec, target)
        elif spec is not None and spec.backend == "onnx_asr":
            _with_mirror_fallback(
                lambda: snapshot_download(
                    repo_id=spec.repo,
                    local_dir=str(target),
                    allow_patterns=_required_files(spec),
                    tqdm_class=self._progress_tqdm(model_id),
                )
            )
        else:
            _with_mirror_fallback(lambda: download_model(model_id, output_dir=str(target)))
        self._publish_done(model_id)
        return target

    def _download_archive(self, spec: WhisperSpec, target: Path) -> None:
        """Fetch ``spec.archive_url`` and unpack the files ``spec`` needs.

        Streams the response straight into the tar decoder, so the archive is
        never written to disk and the download needs no scratch space beyond
        the files themselves. Members are matched on their *basename* against
        :func:`_required_files` and written flat into ``target``: no path out
        of the archive is ever used, so a member naming ``../`` or an absolute
        path cannot escape. A member set that does not cover everything the
        spec needs raises rather than leaving a half-installed model that the
        presence check would keep re-downloading.
        """
        wanted = set(_required_files(spec))
        target.mkdir(parents=True, exist_ok=True)
        extracted: set[str] = set()

        url = spec.archive_url
        with urllib.request.urlopen(url, timeout=_ARCHIVE_TIMEOUT_S) as response:
            total = int(response.headers.get("Content-Length") or 0)
            stream = _ProgressReader(response, self._bus, spec.id, total)
            with tarfile.open(fileobj=stream, mode="r|bz2") as archive:
                for member in archive:
                    name = PurePosixPath(member.name).name
                    if not member.isfile() or name not in wanted or name in extracted:
                        continue
                    source = archive.extractfile(member)
                    if source is None:
                        continue
                    with open(target / name, "wb") as out:
                        shutil.copyfileobj(source, out)
                    extracted.add(name)

        missing = sorted(wanted - extracted)
        if missing:
            raise RuntimeError(
                f"{spec.archive_url} did not contain the files {spec.id!r} needs: "
                f"{', '.join(missing)}"
            )

    def _require_usable_hint(self) -> None:
        """A configured path is the only server the engines use, so no download can fix it."""
        hint = clean_server_path(self._llm_server_hint())
        if hint and not find_servers(hint, self._models_dir):
            raise RuntimeError(
                f"The llama-server path in Settings does not point to a file: {hint}. "
                "Correct it in Settings, Translation, or clear the field."
            )

    def _ensure_llm_server(self, model_id: str) -> None:
        """Install the pinned llama-server build unless a usable one exists."""
        if self._llm_server_present():
            return
        llm_release.install(
            "cuda" if self._cuda_probe() else "cpu",
            self._models_dir,
            lambda done, total: self._bus.publish(
                DownloadProgress(model_id, done, total)
            ),
        )
        clear_server_cache()

    def _fetch_qwen3(self, spec: WhisperSpec, target: Path) -> None:
        """Fetch the pinned revision's files, skipping any already whole."""
        wanted = spec.missing_files(target)
        if wanted:
            self._snapshot(spec, target, wanted, revision=spec.revision)
            left = spec.missing_files(target)
            if left:
                raise RuntimeError(
                    f"{', '.join(left)} downloaded with the wrong size; "
                    "try the download again."
                )

    def _fetch_gguf(self, spec: MtModelSpec, target: Path) -> None:
        self._snapshot(spec, target, [spec.gguf_file])

    def _snapshot(self, spec, target: Path, patterns: list[str], **extra) -> None:
        _with_mirror_fallback(
            lambda: snapshot_download(
                repo_id=spec.repo,
                local_dir=str(target),
                allow_patterns=patterns,
                tqdm_class=self._progress_tqdm(spec.id),
                **extra,
            )
        )

    # -- delete ------------------------------------------------------------

    def delete(self, kind: str, model_id: str) -> None:
        """Remove a downloaded model's directory tree. ``kind`` is ``"mt"`` or
        ``"whisper"`` (else ``ValueError``); a missing dir is a no-op. A model
        in use raises and leaves its files untouched.
        """
        if kind == "mt":
            target = self._models_dir / "mt" / model_id
        elif kind == "whisper":
            target = self._models_dir / "whisper" / model_id
        else:
            raise ValueError(
                f"Unknown model kind: {kind!r}. Expected one of {list(_KINDS)}."
            )
        if target.exists():
            _remove_tree(target)
        spec = (MT_MODELS if kind == "mt" else WHISPER_MODELS).get(model_id)
        if spec is not None and spec.uses_llama_server:
            if kind == "mt":
                # The bench tool's copy would otherwise keep the row "downloaded".
                for folder in gguf_dirs(spec, self._models_dir):
                    if folder.exists():
                        _remove_tree(folder)
            self._prune_llm_server()

    # -- internals ---------------------------------------------------------

    def _prune_llm_server(self) -> None:
        """Remove the downloaded llama-server once no llama.cpp model needs it.
        A folder in use stays: it only caches the build."""
        server = self._models_dir / "llama-server"
        if not server.exists() or self._llm_model_installed():
            return
        if _server_in_use(server):
            _log.warning("Left %s in place; a server is running from it.", server)
            return
        try:
            _remove_tree(server)
        except OSError:
            _log.warning(
                "Left %s in place; a file in it is in use.", server, exc_info=True
            )
        else:
            clear_server_cache()

    def _llm_model_installed(self) -> bool:
        """Whether a downloaded llama.cpp model, translation or voice, still
        depends on the shared llama-server folder."""
        return any(
            find_gguf(s, self._models_dir) is not None
            for s in MT_MODELS.values()
            if s.uses_llama_server
        ) or any(
            not s.missing_files(self.whisper_model_dir(s.id))
            for s in WHISPER_MODELS.values()
            if s.uses_llama_server
        )

    def _progress_tqdm(self, model_id: str) -> type:
        """A tqdm class for ``snapshot_download`` that publishes
        :class:`DownloadProgress` for ``model_id`` from the aggregated BYTES
        bar only.

        snapshot_download builds its tqdm_class twice (bytes bar + file-count
        bar); only the bytes bar publishes (no mixed units). Bytes tracked on
        our own counter (a disabled bar doesn't advance ``self.n``); skipped
        until ``total`` is known.
        """
        bus = self._bus

        class _ProgressTqdm(_HfTqdm):  # type: ignore[misc, valid-type]
            def __init__(self, *args, **kwargs) -> None:
                self._publishes = kwargs.get("unit") == "B"
                self._bytes = int(kwargs.get("initial") or 0)
                # Suppress tqdm's own console bar: we render via the bus, and
                # writing to stderr (None in the windowed .exe) raised
                # 'NoneType has no write'. total/n are still grown when disabled,
                # so byte accounting is unaffected.
                kwargs["disable"] = True
                super().__init__(*args, **kwargs)

            def update(self, n: float | None = 1) -> bool | None:
                displayed = super().update(n)
                if self._publishes:
                    if n:
                        self._bytes += int(n)
                    total = int(self.total or 0)
                    if total:
                        bus.publish(DownloadProgress(model_id, self._bytes, total))
                return displayed

        return _ProgressTqdm

    def _publish_done(self, model_id: str) -> None:
        self._bus.publish(DownloadProgress(model_id, 1, 1, done=True))
