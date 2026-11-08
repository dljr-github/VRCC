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
    models_dir: Path | None = None,
    server_path: str = "",
):
    """Build the (unloaded) STT engine for ``model_id`` (default ``cfg.model``;
    hot-swaps pass the swap's target id while keeping the live ``cfg``).

    The backend comes from the registry; ids it does not know get the
    faster-whisper engine, as free-form model ids always have. Engine modules
    import lazily so building the stack never pulls native runtimes early.
    ``models_dir`` and ``server_path`` (the configured llama-server) are read
    only by Qwen3-ASR.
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

        if models_dir is None:
            raise ValueError("models_dir is required for a llama.cpp voice model")
        return Qwen3LlamaEngine(cfg, spec, model_dir, bus, models_dir, server_path)

    from vrcc.stt.engine import SttEngine

    return SttEngine(cfg, model_dir, bus)
