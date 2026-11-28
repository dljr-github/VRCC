"""Qwen3-ASR speech recognition through a llama.cpp ``llama-server`` child.

Same duck-typed contract as :class:`vrcc.stt.engine.SttEngine` (load /
warm_up / unload / transcribe). The server runs one slot on its own free port,
is killed with the app by :mod:`vrcc.translate.llm_proc`, and coexists with the
translation engine's server.

Silence is the hard part. With the language forced, every model measured here
wrote text for pure silence (benchmarks/QWEN3_ASR.md on branch
stt-qwen3-asr-bench). Left on auto, Qwen3-ASR answers ``language None`` for
silence and synthetic noise, so every utterance is decoded on auto first and
that answer decides whether there is speech. Real room noise is not that clean:
tools/bench_qwen3_gate.py measured auto text on room noise before speech onset,
and its mean token logprob sat well below speech's, so a gate on that mean
(``_MIN_MEAN_LOGPROB``) drops it. A pinned spoken language is applied
afterwards, as a second decode of audio already known to hold speech, and only
when auto heard something else. Zero Qt.
"""

from __future__ import annotations

import logging
import subprocess
import time
from pathlib import Path

import numpy as np

from vrcc.core.bus import EventBus
from vrcc.core.config import SttConfig
from vrcc.core.events import EngineStateChanged
from vrcc.core.hardware import resolved_device
from vrcc.core.languages import get
from vrcc.stt import qwen3_protocol as proto
from vrcc.stt.decision_log import Decision, audio_seconds, log_decision
from vrcc.stt.engine import SttResult
from vrcc.stt.registry import WhisperSpec
from vrcc.translate import llm_proc

logger = logging.getLogger("vrcc.stt.qwen3_llama")

_CONTEXT = 4096
_HEALTH_TIMEOUT_S = 120.0
# A caption waits on this call, so a stuck server must not hold it for long.
_REQUEST_TIMEOUT_S = 15.0
# The first audio request after a fresh install compiles CUDA kernels.
_WARM_UP_TIMEOUT_S = 300.0

# Below 0.1 s the encoder has nothing to read.
_MIN_SAMPLES = proto.SAMPLE_RATE // 10
# About -60 dBFS: audio this quiet holds no speech, so the call is skipped.
_MIN_PEAK = 1e-3
# Mean logprob of the transcript tokens. tools/bench_qwen3_gate.py, FLEURS
# ja/ko/zh, 2026-11-08, pinned Q8_0 files: at -0.4 the 1.7B model dropped 1 of
# 120 speech cuts and kept none of the 33 room-noise lead-ins that produced
# text. The 0.6B model is more confident on noise: 3 of 120 speech cuts
# dropped, 11 of 47 lead-ins kept (some of those are a quiet sentence start).
_MIN_MEAN_LOGPROB = -0.4


class Qwen3LlamaEngine:
    """One ``llama-server`` serving one Qwen3-ASR GGUF plus its audio projector.

    Single-caller contract like the other STT engines: the pipeline's engine
    slot serializes ``transcribe()`` against ``unload()``. ``launcher`` is
    injectable for tests.
    """

    def __init__(
        self,
        cfg: SttConfig,
        spec: WhisperSpec,
        model_dir: Path,
        bus: EventBus,
        models_dir: Path,
        server_path: str = "",
        launcher=llm_proc.start,
    ) -> None:
        self._cfg = cfg
        self._spec = spec
        self._model_dir = Path(model_dir)
        self._bus = bus
        self._models_dir = Path(models_dir)
        self._server_path = server_path
        self._launcher = launcher
        self._proc: subprocess.Popen | None = None
        self._base_url: str | None = None
        self._device: str | None = None
        self._marker = ""
        self.fail_fast = False

    # -- lifecycle -----------------------------------------------------------

    def load(self) -> None:
        """Start the server and wait for the model to load.

        Publishes ``loading`` then ``ready``; a missing binary or file
        publishes ``failed`` and re-raises.
        """
        self._bus.publish(EngineStateChanged("stt", "loading"))
        try:
            servers = llm_proc.find_servers(self._server_path, self._models_dir)
            if not servers:
                raise RuntimeError(
                    "llama-server was not found. Download the Qwen3-ASR model "
                    "in the Models window, or set the llama-server path in "
                    "Settings, Translation."
                )
            model, mmproj = self._files()
            gpu = resolved_device(
                self._cfg.device, self._cfg.device_index, self._spec.id
            ) == "cuda"
            running = llm_proc.start_best(
                servers, model, gpu, bus=self._bus, channel="stt",
                ctx_size=_CONTEXT,
                build_cmd=lambda use_gpu: self._extra_args(mmproj, use_gpu),
                launcher=self._launcher, probe=self._fetch_marker,
                health_timeout=_HEALTH_TIMEOUT_S,
                device_index=self._cfg.device_index, fail_fast=self.fail_fast,
            )
            self._device = running.device
            self._proc = running.proc
            self._base_url = running.base_url
            self._bus.publish(EngineStateChanged("stt", "ready", running.device))
        except Exception as exc:
            self.unload()
            self._bus.publish(EngineStateChanged("stt", "failed", str(exc)))
            raise

    def _files(self) -> tuple[Path, Path]:
        missing = self._spec.missing_files(self._model_dir)
        if missing:
            raise RuntimeError(
                f"{missing[0]} is missing or incomplete in {self._model_dir}; "
                "download the model again in the Models window."
            )
        model, mmproj = (self._model_dir / name for name, _size in self._spec.files)
        return model, mmproj

    def _extra_args(self, mmproj: Path, gpu: bool) -> list[str]:
        args = ["--mmproj", str(mmproj), "--parallel", "1"]
        if not gpu:
            args.append("--no-mmproj-offload")
        if self._cfg.cpu_threads > 0:
            args += ["--threads", str(self._cfg.cpu_threads)]
        return args

    def _fetch_marker(self, base_url: str) -> None:
        """Read the placeholder the server wants where the audio goes. Without
        it the server answers 400 'Failed to tokenize prompt'."""
        marker = llm_proc.get_json(f"{base_url}/props", 10).get("media_marker")
        if not marker:
            raise RuntimeError(
                "llama-server reports no media marker; it was built without audio input"
            )
        self._marker = marker

    def warm_up(self) -> None:
        """Decode one second of low noise to compile kernels and fill the
        allocator. The reply is ignored; a failure means the engine is unhealthy."""
        try:
            rng = np.random.default_rng(0)
            noise = (rng.standard_normal(proto.SAMPLE_RATE) * 0.01).astype(np.float32)
            self.decode_raw(noise, None, _WARM_UP_TIMEOUT_S)
        except Exception:
            # The caller drops an engine whose warm-up failed without
            # unloading it, which would leave the server child running.
            self.unload()
            raise

    def unload(self) -> None:
        """Stop the server. Safe to call when not loaded."""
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

    # -- transcription -------------------------------------------------------

    def transcribe(
        self, samples: np.ndarray, detect_language: bool = False
    ) -> SttResult | None:
        """Transcribe mono float32 16 kHz ``samples``.

        Returns ``None`` for audio too short or too quiet to hold speech, when
        the model heard no speech, for a runaway decode, or when the transcript
        scores below ``_MIN_MEAN_LOGPROB``. ``detect_language`` skips the
        pinned-language decode, for speech captured from the speakers. Raises
        ``RuntimeError`` before :meth:`load`.
        """
        if self._base_url is None:
            raise RuntimeError(
                "Qwen3LlamaEngine.transcribe() called before a successful "
                "load(); call load() first."
            )
        decision = Decision("qwen3", audio_seconds(samples))
        try:
            result = self._decide(
                np.ascontiguousarray(samples, dtype=np.float32),
                detect_language, decision,
            )
        except Exception:
            decision.verdict = "error"
            log_decision(logger, decision)
            raise
        log_decision(logger, decision)
        return result

    def _decide(
        self, samples: np.ndarray, detect_language: bool, decision: Decision
    ) -> SttResult | None:
        if len(samples) < _MIN_SAMPLES:
            decision.verdict = "too_short"
            return None
        if max(samples.max(), -samples.min()) < _MIN_PEAK:
            decision.verdict = "silent"
            return None
        reply = self.decode_raw(samples, None)
        code = proto.NAME_TO_CODE.get(reply.language) if reply.language else None
        decision.language = code
        decision.avg_logprob = reply.mean_logprob
        if reply.truncated:
            decision.verdict = "runaway"
            return None
        if reply.language is None or not reply.text:
            decision.verdict = "no_speech"
            return None
        if reply.mean_logprob is not None and reply.mean_logprob < _MIN_MEAN_LOGPROB:
            decision.verdict = "gated_avg_logprob"
            return None
        text, logprob = reply.text, reply.mean_logprob
        pinned = None if detect_language else self._pinned_code()
        if pinned is not None and code != pinned:
            started = time.perf_counter()
            forced = self.decode_raw(samples, proto.CODE_TO_NAME[pinned])
            decision.redecode_s = time.perf_counter() - started
            if forced.truncated:
                decision.verdict = "runaway"
                return None
            if not forced.text:
                decision.verdict = "empty"
                return None
            text, code = forced.text, pinned
            if forced.mean_logprob is not None:
                logprob = forced.mean_logprob
        if code is None:
            decision.verdict = "unknown_language"
            return None
        decision.used_language = code
        decision.avg_logprob = logprob
        decision.chars = len(text)
        return SttResult(
            text=text,
            language=code,
            avg_logprob=logprob if logprob is not None else 0.0,
            no_speech_prob=0.0,
        )

    def _pinned_code(self) -> str | None:
        """The configured spoken language as a code this model can be forced
        to, else ``None`` (auto, or outside the model's set).

        Read per call: the spoken-language combo writes to the live config
        without rebuilding the engine.
        """
        source = self._cfg.source_language
        if source == "auto":
            return None
        code = get(source).whisper
        return code if code in (self._spec.languages or ()) else None

    def decode_raw(
        self, samples: np.ndarray, forced: str | None,
        timeout: float = _REQUEST_TIMEOUT_S,
    ) -> proto.Reply:
        body = proto.request_body(self._marker, samples, forced)
        reply = llm_proc.post_json(f"{self._base_url}/completion", body, timeout)
        return proto.parse_reply(reply, forced)
