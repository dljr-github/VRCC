"""HY-MT1.5 translation through a llama.cpp ``llama-server`` child process.

Same public surface as :class:`vrcc.translate.engine.TranslateEngine`, so the
pipeline needs no branch. The server runs one slot per chatbox target
(``--parallel 3``) and ``translate()`` sends one chat request per target at the
same time, so the decodes share the GPU the way NLLB's batched call does.

Licence: the Tencent HY Community License does not apply in the European
Union, the United Kingdom or South Korea. Zero Qt.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vrcc.core.bus import EventBus
from vrcc.core.config import TranslateConfig
from vrcc.core.events import EngineStateChanged
from vrcc.core.hardware import resolved_device
from vrcc.core.languages import Language, get
from vrcc.translate import llm_proc
from vrcc.translate.llm_prompts import (
    SAMPLING,
    collapse_runaway,
    max_tokens_for,
    render_prompt,
    supports,
)
from vrcc.translate.punctuation import normalize
from vrcc.translate.registry import MtModelSpec, distinct_targets

logger = logging.getLogger("vrcc.translate.llm_engine")

_PARALLEL = 3
_CTX_PER_SLOT = 1024
_HEALTH_TIMEOUT_S = 300.0
_REQUEST_TIMEOUT_S = 60.0


def _post_json(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _maybe(display: str):
    try:
        return get(display)
    except KeyError:
        return None


class LlmTranslateEngine:
    """One ``llama-server`` serving one GGUF translation model.

    Single-caller contract like the CT2 engine: ``unload()`` is serialized
    against ``translate()`` by the pipeline's engine slot. ``post`` and
    ``launcher`` are injectable for tests.
    """

    def __init__(
        self,
        spec: MtModelSpec,
        models_dir: Path,
        cfg: TranslateConfig,
        bus: EventBus,
        post=_post_json,
        launcher=llm_proc.start,
    ) -> None:
        self._spec = spec
        self._models_dir = Path(models_dir)
        self._cfg = cfg
        self._bus = bus
        self._post = post
        self._launcher = launcher
        self._proc: subprocess.Popen | None = None
        self._pool: ThreadPoolExecutor | None = None
        self._base_url: str | None = None
        self._device: str | None = None

    # -- lifecycle ---------------------------------------------------------

    def load(self) -> None:
        """Start the server and wait for it to report the model loaded.

        Publishes ``loading`` then ``ready`` (``detail="llama.cpp gpu"``). A
        CUDA start that fails is retried once on the CPU (``fallback_cpu``);
        a missing binary or model publishes ``failed`` and re-raises.
        """
        self._bus.publish(EngineStateChanged("mt", "loading"))
        try:
            servers = llm_proc.find_servers(
                self._cfg.llm_server_path, self._models_dir
            )
            if not servers:
                raise RuntimeError(
                    "llama-server was not found. Download the HY-MT model in "
                    "the Models window, or set the llama-server path in "
                    "Settings, Translation."
                )
            gguf = llm_proc.find_gguf(self._spec, self._models_dir)
            if gguf is None:
                raise RuntimeError(
                    f"The {self._spec.gguf_file} model file is not downloaded."
                )
            gpu = resolved_device(self._cfg.device, self._cfg.device_index) == "cuda"
            failure = None
            for server in servers:
                try:
                    self._start_best(server, gguf, gpu)
                    break
                except RuntimeError as exc:
                    failure = exc
                    logger.warning("llama-server %s failed: %s", server, exc)
            else:
                raise failure
            self._pool = ThreadPoolExecutor(max_workers=_PARALLEL)
            self._bus.publish(EngineStateChanged("mt", "ready", self._device))
        except Exception as exc:
            self.unload()
            self._bus.publish(EngineStateChanged("mt", "failed", str(exc)))
            raise

    def _start_best(self, server: Path, gguf: Path, gpu: bool) -> None:
        """Start on the GPU when the build has a GPU backend, retrying once on
        the CPU; a build without one goes straight to the CPU."""
        gpu = gpu and llm_proc.gpu_capable(server)
        try:
            self._start(server, gguf, 99 if gpu else 0)
        except RuntimeError as exc:
            if not gpu:
                raise
            self._bus.publish(EngineStateChanged("mt", "fallback_cpu", str(exc)))
            self._start(server, gguf, 0)

    def _start(self, server: Path, gguf: Path, gpu_layers: int) -> None:
        port = llm_proc.free_port()
        self._base_url = f"http://127.0.0.1:{port}"
        cmd = [
            str(server), "-m", str(gguf),
            "--host", "127.0.0.1", "--port", str(port),
            "--parallel", str(_PARALLEL),
            "--ctx-size", str(_CTX_PER_SLOT * _PARALLEL),
            "--n-gpu-layers", str(gpu_layers),
        ]
        try:
            self._proc = self._launcher(cmd, subprocess.DEVNULL)
        except OSError as exc:
            raise RuntimeError(f"llama-server could not be started: {exc}") from exc
        try:
            self._wait_healthy()
        except Exception:
            self._stop_process()
            raise
        self._device = "llama.cpp gpu" if gpu_layers else "llama.cpp cpu"

    def _wait_healthy(self) -> None:
        deadline = time.monotonic() + _HEALTH_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited with code {self._proc.returncode}"
                )
            try:
                with urllib.request.urlopen(f"{self._base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass  # still starting, or 503 while the model loads
            time.sleep(0.25)
        raise RuntimeError("llama-server did not become ready in time")

    def warm_up(self) -> None:
        """One throwaway translation; a failure means the server is unhealthy."""
        source = get("English")
        target = next(
            (t for t in (_maybe(n) for n in self._cfg.targets)
             if t is not None and t != source and supports(t)),
            get("Japanese"),
        )
        if not self.translate("hello", source, [target]):
            raise RuntimeError(
                "MT warm-up produced no output; the engine cannot be verified"
            )

    def unload(self) -> None:
        """Stop the server. Safe to call when not loaded."""
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        self._stop_process()
        self._base_url = None

    def _stop_process(self) -> None:
        if self._proc is not None:
            llm_proc.stop(self._proc)
            self._proc = None

    # -- translation -------------------------------------------------------

    def _one(self, text: str, src: Language, tgt: Language) -> str:
        body = {
            "messages": [{"role": "user", "content": render_prompt(text, src, tgt)}],
            "max_tokens": max_tokens_for(text),
            "seed": 0,
            "stream": False,
            **SAMPLING,
        }
        reply = self._post(
            f"{self._base_url}/v1/chat/completions", body, _REQUEST_TIMEOUT_S
        )
        content = reply["choices"][0]["message"].get("content") or ""
        return collapse_runaway(content.strip())

    def translate(
        self, text: str, src: Language, targets: list[Language]
    ) -> list[tuple[str, str]]:
        """Translate ``text`` into every distinct supported target at once.

        Returns ``[(target.display, text), ...]`` in target order. The list can
        be shorter than ``targets``: the source language and languages the
        model does not cover are left out. Raises ``RuntimeError`` before
        :meth:`load`.
        """
        pool = self._pool
        if pool is None or self._base_url is None:
            raise RuntimeError(
                "LlmTranslateEngine.translate() called before a successful "
                "load(); call load() first."
            )
        wanted = [
            t for t in distinct_targets("llm", list(targets), src) if supports(t)
        ]
        outs = list(pool.map(lambda t: self._one(text, src, t), wanted))
        return [(t.display, normalize(o, t)) for t, o in zip(wanted, outs)]
