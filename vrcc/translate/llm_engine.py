"""HY-MT1.5 translation through a llama.cpp ``llama-server`` child process.

Same public surface as :class:`vrcc.translate.engine.TranslateEngine`, so the
pipeline needs no branch. The server runs one slot per chatbox target
(``--parallel 3``) and ``translate()`` sends one chat request per target at the
same time, so the decodes share the GPU the way NLLB's batched call does.

Licence: the Tencent HY Community License does not apply in the European
Union, the United Kingdom or South Korea. Zero Qt.
"""

from __future__ import annotations

import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vrcc.core.bus import EventBus
from vrcc.core.config import TranslateConfig
from vrcc.core.events import EngineStateChanged
from vrcc.core.hardware import resolved_device
from vrcc.core.languages import Language, get
from vrcc.translate import llm_proc
from vrcc.translate.engine import maybe_language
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
_HEALTH_TIMEOUT_S = 120.0
# A caption waits on this call, so a stuck server must not hold it for long.
_REQUEST_TIMEOUT_S = 10.0
# The first request after a fresh install compiles CUDA kernels.
_WARM_UP_TIMEOUT_S = 300.0


class LlmTranslateEngine:
    """One ``llama-server`` serving one GGUF translation model.

    Single-caller contract like the CT2 engine: ``unload()`` is serialized
    against ``translate()`` by the pipeline's engine slot. ``launcher`` is
    injectable for tests.
    """

    def __init__(
        self,
        spec: MtModelSpec,
        models_dir: Path,
        cfg: TranslateConfig,
        bus: EventBus,
        launcher=llm_proc.start,
    ) -> None:
        self._spec = spec
        self._models_dir = Path(models_dir)
        self._cfg = cfg
        self._bus = bus
        self._launcher = launcher
        self._proc: subprocess.Popen | None = None
        self._pool: ThreadPoolExecutor | None = None
        self._base_url: str | None = None
        self._device: str | None = None
        self._timeout = _REQUEST_TIMEOUT_S
        self.fail_fast = False

    # -- lifecycle ---------------------------------------------------------

    def load(self) -> None:
        """Start the server and wait for it to report the model loaded.

        Publishes ``loading`` then ``ready``; a missing binary or model
        publishes ``failed`` and re-raises.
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
            running = llm_proc.start_best(
                servers, gguf, gpu, bus=self._bus, channel="mt",
                ctx_size=_CTX_PER_SLOT * _PARALLEL,
                build_cmd=lambda _gpu: ["--parallel", str(_PARALLEL)],
                launcher=self._launcher, health_timeout=_HEALTH_TIMEOUT_S,
                device_index=self._cfg.device_index, fail_fast=self.fail_fast,
            )
            self._device = running.device
            self._proc = running.proc
            self._base_url = running.base_url
            self._pool = ThreadPoolExecutor(max_workers=_PARALLEL)
            self._bus.publish(EngineStateChanged("mt", "ready", running.device))
        except Exception as exc:
            self.unload()
            self._bus.publish(EngineStateChanged("mt", "failed", str(exc)))
            raise

    def warm_up(self) -> None:
        """One throwaway translation; a failure means the server is unhealthy."""
        try:
            source = get("English")
            target = next(
                (t for t in (maybe_language(n) for n in self._cfg.targets)
                 if t is not None and t != source and supports(t)),
                get("Japanese"),
            )
            self._timeout = _WARM_UP_TIMEOUT_S
            try:
                produced = self.translate("hello", source, [target])
            finally:
                self._timeout = _REQUEST_TIMEOUT_S
            if not produced:
                raise RuntimeError(
                    "MT warm-up produced no output; the engine cannot be verified"
                )
        except Exception:
            # The caller drops an engine whose warm-up failed without
            # unloading it, which would leave the server child running.
            self.unload()
            raise

    def unload(self) -> None:
        """Stop the server. Safe to call when not loaded."""
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        self._stop_process()
        self._base_url = None
        self._device = None

    def server_running(self) -> bool:
        """Whether the server child is still alive."""
        return self._proc is not None and self._proc.poll() is None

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
        reply = llm_proc.post_json(
            f"{self._base_url}/v1/chat/completions", body, self._timeout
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
