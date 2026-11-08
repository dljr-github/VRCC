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

import json
import logging
import subprocess
import tempfile
import time
import urllib.request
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
_HEALTH_TIMEOUT_S = 300.0
_REQUEST_TIMEOUT_S = 60.0
# The first audio request after a fresh install compiles CUDA kernels.
_WARM_UP_TIMEOUT_S = 300.0
_WARM_UP_SAMPLES = proto.SAMPLE_RATE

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


def _post_json(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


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
        self._log = None
        self._base_url: str | None = None
        self._marker = ""
        self._device: str | None = None

    # -- lifecycle -----------------------------------------------------------

    def load(self) -> None:
        """Start the server and wait for the model to load.

        Publishes ``loading`` then ``ready`` (``detail="llama.cpp gpu"`` or
        ``"llama.cpp cpu"``). A CUDA start that fails is retried once on the
        CPU (``fallback_cpu``). A missing binary or file publishes ``failed``
        and re-raises.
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
            failure = None
            for server in servers:
                try:
                    self._start_best(server, model, mmproj, gpu)
                    break
                except RuntimeError as exc:
                    failure = exc
                    logger.warning("llama-server %s failed: %s", server, exc)
            else:
                raise failure
            self._bus.publish(EngineStateChanged("stt", "ready", self._device))
        except Exception as exc:
            self.unload()
            self._bus.publish(EngineStateChanged("stt", "failed", str(exc)))
            raise

    def _files(self) -> tuple[Path, Path]:
        paths = []
        for name, size in self._spec.files:
            path = self._model_dir / name
            if not path.is_file() or path.stat().st_size != size:
                raise RuntimeError(
                    f"{name} is missing or incomplete in {self._model_dir}; "
                    "download the model again in the Models window."
                )
            paths.append(path)
        return paths[0], paths[1]

    def _start_best(self, server: Path, model: Path, mmproj: Path, gpu: bool) -> None:
        gpu = gpu and llm_proc.gpu_capable(server)
        try:
            self._start(server, model, mmproj, gpu)
        except RuntimeError as exc:
            if not gpu:
                raise
            self._bus.publish(EngineStateChanged("stt", "fallback_cpu", str(exc)))
            self._start(server, model, mmproj, False)

    def _start(self, server: Path, model: Path, mmproj: Path, gpu: bool) -> None:
        port = llm_proc.free_port()
        self._base_url = f"http://127.0.0.1:{port}"
        cmd = [
            str(server), "-m", str(model), "--mmproj", str(mmproj),
            "--host", "127.0.0.1", "--port", str(port), "--no-webui",
            "--parallel", "1", "--ctx-size", str(_CONTEXT),
            "--n-gpu-layers", "99" if gpu else "0",
        ]
        if not gpu:
            cmd += ["--no-mmproj-offload"]
            if llm_proc.gpu_capable(server):
                cmd += ["--device", "none"]
        if self._cfg.cpu_threads > 0:
            cmd += ["--threads", str(self._cfg.cpu_threads)]
        self._log = tempfile.TemporaryFile()
        try:
            self._proc = self._launcher(cmd, self._log)
        except OSError as exc:
            self._close_log()
            raise RuntimeError(f"llama-server could not be started: {exc}") from exc
        try:
            llm_proc.wait_healthy(self._proc, self._base_url, _HEALTH_TIMEOUT_S)
            self._marker = self._fetch_marker()
        except Exception as exc:
            detail = self._log_tail()
            self._stop_process()
            raise RuntimeError(f"{exc}{': ' + detail if detail else ''}") from exc
        self._device = "llama.cpp gpu" if gpu else "llama.cpp cpu"

    def _fetch_marker(self) -> str:
        """The placeholder the server wants where the audio goes. Without it the
        server answers 400 'Failed to tokenize prompt'."""
        with urllib.request.urlopen(f"{self._base_url}/props", timeout=10) as resp:
            marker = json.loads(resp.read().decode("utf-8")).get("media_marker")
        if not marker:
            raise RuntimeError(
                "llama-server reports no media marker; it was built without audio input"
            )
        return marker

    def _log_tail(self) -> str:
        if self._log is None:
            return ""
        try:
            self._log.seek(0)
            lines = self._log.read().decode("utf-8", "replace").strip().splitlines()
        except (OSError, ValueError):
            return ""
        return lines[-1][:300] if lines else ""

    def warm_up(self) -> None:
        """Decode one second of low noise to compile kernels and fill the
        allocator. The reply is ignored; a failure means the engine is unhealthy."""
        rng = np.random.default_rng(0)
        noise = (rng.standard_normal(_WARM_UP_SAMPLES) * 0.01).astype(np.float32)
        self._decode(noise, None, _WARM_UP_TIMEOUT_S)

    def unload(self) -> None:
        """Stop the server. Safe to call when not loaded."""
        self._stop_process()
        self._base_url = None

    def _stop_process(self) -> None:
        if self._proc is not None:
            llm_proc.stop(self._proc)
            self._proc = None
        self._close_log()

    def _close_log(self) -> None:
        if self._log is not None:
            self._log.close()
            self._log = None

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
        if float(np.max(np.abs(samples))) < _MIN_PEAK:
            decision.verdict = "silent"
            return None
        reply = self._decode(samples, None)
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
        text = reply.text
        pinned = None if detect_language else self._pinned_code()
        if pinned is not None and code != pinned:
            started = time.perf_counter()
            forced = self._decode(samples, proto.CODE_TO_NAME[pinned])
            decision.redecode_s = time.perf_counter() - started
            if forced.truncated or not forced.text:
                decision.verdict = "empty"
                return None
            text, code = forced.text, pinned
        if code is None:
            decision.verdict = "unknown_language"
            return None
        decision.used_language = code
        decision.chars = len(text)
        return SttResult(
            text=text,
            language=code,
            avg_logprob=reply.mean_logprob if reply.mean_logprob is not None else 0.0,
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

    def _decode(
        self, samples: np.ndarray, forced: str | None,
        timeout: float = _REQUEST_TIMEOUT_S,
    ) -> proto.Reply:
        body = proto.request_body(self._marker, samples, forced)
        reply = _post_json(f"{self._base_url}/completion", body, timeout)
        return proto.parse_reply(reply, forced)
