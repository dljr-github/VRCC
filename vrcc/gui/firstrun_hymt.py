"""The first-run wizard's HY-MT1.5 translation option.

Split out of :mod:`vrcc.gui.firstrun` for the 500-line cap. Functions take the
wizard, the way :mod:`vrcc.gui.firstrun_languages` does.

The option swaps the translation model of an otherwise unchanged plan. It needs
what Qwen3-ASR needs (a card the pinned CUDA build supports, the GPU device
chosen, room next to VRChat, from the measured peaks of both models) plus
translation switched on and a "They read" language the model writes.
"""

from __future__ import annotations

from vrcc.gui.firstrun_option import BLOCKED, CPU, HIDDEN, OK, apply_state
from vrcc.gui.model_labels import fmt_size
from vrcc.i18n import tr
from vrcc.translate.llm_prompts import HY_MT_LANGUAGES
from vrcc.translate.registry import MT_MODELS

__all__ = [
    "MODEL_ID", "add_option", "chosen", "licence_note", "licence_restricted",
    "state", "sync",
]

MODEL_ID = "hy-mt1.5-1.8b-q4"

# The Tencent HY Community License does not apply in these territories (the
# EU, the United Kingdom and South Korea), so the model is offered there but
# never pre-selected.
_RESTRICTED = frozenset(
    "AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI "
    "ES SE GB KR".split()
)


def licence_restricted() -> bool:
    from PySide6.QtCore import QLocale

    parts = QLocale.system().name().replace("-", "_").split("_")
    return len(parts) > 1 and parts[-1].upper() in _RESTRICTED


def licence_note() -> str:
    return tr(
        "HY-MT1.5 is under the Tencent HY Community License, which does not "
        "apply in the European Union, the United Kingdom or South Korea."
    )


def add_option(wizard, layout) -> None:
    """Build the tick and its note into ``layout``."""
    from PySide6.QtWidgets import QCheckBox, QLabel

    wizard._hymt_offered = wizard._llama_rec.translate == MODEL_ID
    wizard._hymt_ok = False
    wizard._hymt_check = QCheckBox(tr("HY-MT1.5 for translation"))
    wizard._hymt_check.clicked.connect(wizard._on_hymt_toggled)
    wizard._hymt_note = QLabel()
    wizard._hymt_note.setWordWrap(True)
    wizard._hymt_note.setStyleSheet(f"color: {wizard._p['muted']};")
    layout.addWidget(wizard._hymt_check)
    layout.addWidget(wizard._hymt_note)


def _note() -> str:
    from vrcc.gui.firstrun_qwen3 import server_mb

    return tr(
        "Downloads {size}, plus a helper program ({server}) unless VRCC "
        "already has it.",
        size=fmt_size(MT_MODELS[MODEL_ID].size_mb), server=fmt_size(server_mb()),
    )


def state(wizard) -> str:
    """hidden: no usable card, no room beside the voice model, or translation
    switched off.
    cpu: runnable, but Run on is CPU. blocked: the "They read" language is
    one the model does not write."""
    if not wizard._hymt_offered or not wizard._translation_enabled():
        return HIDDEN
    if wizard._cpu_chosen():
        return CPU
    if wizard._target_combo.currentText() not in HY_MT_LANGUAGES:
        return BLOCKED
    return OK


def sync(wizard) -> None:
    current = state(wizard)
    wizard._hymt_ok = current == OK
    reason = None
    if current == BLOCKED:
        reason = tr(
            "HY-MT1.5 cannot translate into {language}.",
            language=wizard._target_combo.currentText(),
        )
    apply_state(
        wizard._hymt_check, wizard._hymt_note, current, _note(), reason,
        "hymt" in wizard._declined,
    )


def chosen(wizard) -> str | None:
    """The HY-MT id when the option is ticked and usable."""
    ok = wizard._hymt_ok and wizard._hymt_check.isChecked()
    return MODEL_ID if ok else None
