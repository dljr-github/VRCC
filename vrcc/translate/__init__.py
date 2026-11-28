"""Machine translation engines (CTranslate2 and llama.cpp)."""

from __future__ import annotations

from pathlib import Path

from vrcc.core.bus import EventBus
from vrcc.core.config import TranslateConfig
from vrcc.translate.registry import MtModelSpec


def create_mt_engine(
    spec: MtModelSpec,
    models_dir: Path,
    cfg: TranslateConfig,
    bus: EventBus,
    guarded: bool = False,
):
    """Build the (unloaded) engine for ``spec``: a llama.cpp engine for the llm
    family, else the CTranslate2 one. Both share the load/warm_up/unload/
    translate contract. Imports lazily so building the stack never pulls a
    native runtime early. With ``guarded``, a llama.cpp engine that fails hands
    over to the downloaded NLLB model instead of ending translation.
    """
    if spec.uses_llama_server:
        from vrcc.translate.llm_engine import LlmTranslateEngine

        if not guarded:
            return LlmTranslateEngine(spec, models_dir, cfg, bus)
        from vrcc.core.engine_fallback import FallbackEngine, HoldFailures, proven_mt_id
        from vrcc.translate.registry import MT_MODELS

        held = HoldFailures(bus)
        primary = LlmTranslateEngine(spec, models_dir, cfg, held)

        def build_proven():
            proven = proven_mt_id(Path(models_dir))
            if proven is None:
                return None
            return create_mt_engine(MT_MODELS[proven], models_dir, cfg, bus)

        return FallbackEngine(
            "mt", primary, held, build_proven, bus,
            backup_exists=lambda: proven_mt_id(Path(models_dir)) is not None,
        )

    from vrcc.translate.engine import TranslateEngine

    return TranslateEngine(spec, Path(models_dir) / "mt" / spec.id, cfg, bus)
