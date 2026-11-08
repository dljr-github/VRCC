"""Machine translation engines (CTranslate2 and llama.cpp)."""

from __future__ import annotations

from pathlib import Path

from vrcc.core.bus import EventBus
from vrcc.core.config import TranslateConfig
from vrcc.translate.registry import MtModelSpec


def create_mt_engine(
    spec: MtModelSpec, models_dir: Path, cfg: TranslateConfig, bus: EventBus
):
    """Build the (unloaded) engine for ``spec``: a llama.cpp engine for the llm
    family, else the CTranslate2 one. Both share the load/warm_up/unload/
    translate contract. Imports lazily so building the stack never pulls a
    native runtime early.
    """
    if spec.uses_llama_server:
        from vrcc.translate.llm_engine import LlmTranslateEngine

        return LlmTranslateEngine(spec, models_dir, cfg, bus)

    from vrcc.translate.engine import TranslateEngine

    return TranslateEngine(spec, Path(models_dir) / "mt" / spec.id, cfg, bus)
