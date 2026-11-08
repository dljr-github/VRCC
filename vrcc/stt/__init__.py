"""Speech-to-text engines (faster-whisper, onnx-asr, SenseVoice and Qwen3-ASR)."""

from __future__ import annotations

from pathlib import Path

from vrcc.core.bus import EventBus
from vrcc.core.config import SttConfig
from vrcc.stt.registry import WHISPER_MODELS


def create_stt_engine(
    cfg: SttConfig,
    model_dir: Path,
    bus: EventBus,
    model_id: str | None = None,
    server_path: str = "",
):
    """Build the (unloaded) STT engine for ``model_id`` (default ``cfg.model``;
    hot-swaps pass the swap's target id while keeping the live ``cfg``): an
    :class:`~vrcc.stt.onnx_asr.OnnxAsrEngine` when the registry marks the id
    as onnx-asr-backed (Parakeet), a
    :class:`~vrcc.stt.sensevoice.SenseVoiceEngine` for the SenseVoice backend,
    a :class:`~vrcc.stt.qwen3_llama.Qwen3LlamaEngine` for Qwen3-ASR, else a
    :class:`~vrcc.stt.engine.SttEngine` (faster-whisper -- also the fallback
    for ids the registry doesn't know, preserving the old free-form-model-id
    behavior). All share the same duck-typed load/warm_up/unload/transcribe
    contract. Engine modules import lazily so building the stack never pulls
    native runtimes early.

    ``server_path`` is the configured llama-server (Qwen3-ASR only). The
    downloaded one is found from ``model_dir``, which sits two levels under
    the models folder (``<models>/whisper/<id>``).
    """
    spec = WHISPER_MODELS.get(model_id if model_id is not None else cfg.model)
    if spec is not None and spec.backend == "onnx_asr":
        from vrcc.stt.onnx_asr import OnnxAsrEngine

        return OnnxAsrEngine(cfg, spec, model_dir, bus)

    if spec is not None and spec.backend == "sensevoice":
        from vrcc.stt.sensevoice import SenseVoiceEngine

        return SenseVoiceEngine(cfg, spec, model_dir, bus)

    if spec is not None and spec.backend == "qwen3_llama":
        from vrcc.stt.qwen3_llama import Qwen3LlamaEngine

        models_dir = Path(model_dir).parent.parent
        return Qwen3LlamaEngine(cfg, spec, model_dir, bus, models_dir, server_path)

    from vrcc.stt.engine import SttEngine

    return SttEngine(cfg, model_dir, bus)
