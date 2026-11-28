"""Keep captions running when a llama.cpp engine cannot.

Qwen3-ASR and HY-MT run in a llama-server child, which can fail to start, run
out of VRAM, crash mid-session or stop answering. :class:`FallbackEngine` wraps
one of them. On any such failure it unloads the server, builds the proven
engine (faster-whisper, NLLB) from what is already downloaded, and carries on
with the same call. The user gets one fallback notice (``NOTICE_CODES``). Zero Qt.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from vrcc.core.bus import EventBus
from vrcc.core.events import AppError, EngineStateChanged
from vrcc.i18n import tr, tr_noop
from vrcc.translate import llm_proc
from vrcc.translate.registry import MT_MODELS

logger = logging.getLogger("vrcc.core.engine_fallback")

# Multilingual faster-whisper models, best-balanced first. English-only models
# are left out: the caller's spoken language is not known here.
_STT_FALLBACKS = ("large-v3-turbo", "small", "medium", "large-v3", "base", "tiny")
_MT_FALLBACKS = (
    "nllb-1.3B-int8", "nllb-600M-int8", "nllb-3.3B-int8",
    "m2m100-1.2B-int8", "m2m100-418M-int8",
)

# One slow request is a busy server (a long utterance, a game taking the GPU),
# not a dead one. This many in a row, with the process still alive, is a hang.
MAX_CONSECUTIVE_TIMEOUTS = 3

NOTICE_CODES = {"stt": "ENGINE_FALLBACK_STT", "mt": "ENGINE_FALLBACK_MT"}
# The same sentences sit in vrcc.gui.icons.FRIENDLY_ERRORS under these codes;
# core cannot import that module, so the text is kept in both and a test pins
# them together.
_NOTICE = {
    "stt": tr_noop(
        "The recommended voice model stopped working, so VRCC switched to the "
        "standard voice model."
    ),
    "mt": tr_noop(
        "The recommended translation model stopped working, so VRCC switched "
        "to the standard translation model."
    ),
}


def proven_stt_id(models_dir: Path) -> str | None:
    """The first downloaded faster-whisper model of the fallback order."""
    for model_id in _STT_FALLBACKS:
        if (Path(models_dir) / "whisper" / model_id / "model.bin").is_file():
            return model_id
    return None


def proven_mt_id(models_dir: Path) -> str | None:
    """The first downloaded CTranslate2 translator of the fallback order."""
    for model_id in _MT_FALLBACKS:
        spec = MT_MODELS[model_id]
        folder = Path(models_dir) / "mt" / spec.id
        if (folder / "model.bin").is_file() and (folder / spec.spm_file).is_file():
            return model_id
    return None


class HoldFailures:
    """A bus that forwards everything except an engine's ``failed`` state.

    The wrapped engine reports its own load failure before the wrapper can
    decide to recover, and a recovered failure must not raise the dialog the
    unrecoverable one does.
    """

    def __init__(self, bus: EventBus) -> None:
        self._bus = bus
        self.last_failure = ""

    def publish(self, event) -> None:
        if isinstance(event, EngineStateChanged) and event.state == "failed":
            self.last_failure = event.detail
            return
        self._bus.publish(event)

    def __getattr__(self, name):
        return getattr(self._bus, name)


class FallbackEngine:
    """A llama.cpp engine that hands over to the proven one when it fails.

    Same contract as the engines it wraps (load, warm_up, unload, transcribe or
    translate). The pipeline's engine slot serializes calls, so a hand-over
    never races another call. ``build_proven()`` returns an unloaded engine, or
    ``None`` when no proven model is downloaded. ``backup_exists()`` says
    whether it would return one, so the primary can give up on a broken server
    quickly instead of retrying it on the CPU.
    """

    def __init__(
        self,
        kind: str,
        primary,
        held: HoldFailures,
        build_proven: Callable[[], object | None],
        bus: EventBus,
        backup_exists: Callable[[], bool] | None = None,
    ) -> None:
        self._kind = kind
        self._primary = primary
        self._held = held
        self._build_proven = build_proven
        self._bus = bus
        self._active = primary
        self._dead = False
        self._backup_exists = backup_exists
        self._timeouts = 0

    @property
    def degraded(self) -> bool:
        return self._active is not self._primary

    def __getattr__(self, name):
        # Only reached for names this class lacks: let diagnostics read the
        # active engine's device and precision.
        return getattr(self.__dict__["_active"], name)

    # -- lifecycle -----------------------------------------------------------

    def load(self) -> None:
        if self.degraded:
            return
        if self._backup_exists is not None:
            self._primary.fail_fast = self._backup_exists()
        try:
            self._primary.load()
        except Exception as exc:
            self._hand_over(exc, announce_failure=True)

    def warm_up(self) -> None:
        # A proven engine is warmed as part of the hand-over.
        if self.degraded:
            return
        try:
            self._primary.warm_up()
        except Exception as exc:
            self._hand_over(exc)

    def unload(self) -> None:
        self._primary.unload()
        if self.degraded:
            self._active.unload()

    # -- calls ---------------------------------------------------------------

    def transcribe(self, samples, detect_language: bool = False):
        return self._call(lambda e: e.transcribe(samples, detect_language))

    def translate(self, text, src, targets):
        return self._call(lambda e: e.translate(text, src, targets))

    def _call(self, fn):
        try:
            result = fn(self._active)
        except Exception as exc:
            if self.degraded or self._dead or not self._server_failed(exc):
                raise
            self._hand_over(exc)
            return fn(self._active)
        self._timeouts = 0
        return result

    def _server_failed(self, exc: Exception) -> bool:
        if not self._primary.server_running():
            return True
        if llm_proc.is_timeout(exc):
            self._timeouts += 1
            return self._timeouts >= MAX_CONSECUTIVE_TIMEOUTS
        self._timeouts = 0
        return llm_proc.is_server_failure(exc)

    # -- hand-over -----------------------------------------------------------

    def _hand_over(self, exc: Exception, announce_failure: bool = False) -> None:
        """Replace the primary with the proven engine, or re-raise ``exc``
        when there is none to replace it with."""
        logger.warning("%s llama.cpp engine failed: %s", self._kind, exc)
        self._primary.unload()
        proven = self._build_proven()
        if proven is None:
            if announce_failure:
                detail = self._held.last_failure or str(exc)
                self._bus.publish(EngineStateChanged(self._kind, "failed", detail))
            raise exc
        try:
            proven.load()
            proven.warm_up()
        except Exception:
            self._dead = True
            proven.unload()
            raise
        self._active = proven
        self._bus.publish(AppError(NOTICE_CODES[self._kind], tr(_NOTICE[self._kind]), str(exc)))
