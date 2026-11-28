"""The first-run wizard's Qwen3-ASR voice option.

Split out of :mod:`vrcc.gui.firstrun` for the 500-line cap. Functions take the
wizard, the way :mod:`vrcc.gui.firstrun_languages` does.

The option swaps the voice model of an otherwise unchanged plan, and only on a
machine where the model can run: a card the pinned CUDA build supports, the
GPU device chosen, and enough memory left for it next to VRChat.
:mod:`vrcc.gui.firstrun_recommend` pre-selects it where it can run.
"""

from __future__ import annotations

from vrcc.gui import model_prompts
from vrcc.gui.firstrun_option import BLOCKED, CPU, HIDDEN, OK, apply_state
from vrcc.gui.model_labels import fmt_size
from vrcc.i18n import tr
from vrcc.stt.registry import WHISPER_MODELS
from vrcc.translate import llm_release

__all__ = ["add_option", "chosen", "server_mb", "set_live", "state", "sync"]

_DEFAULT = "qwen3-asr-1.7b-q8"


def server_mb() -> int:
    return round(llm_release.variant_bytes("cuda") / 1_000_000)


def add_option(wizard, layout) -> None:
    """Build the tick and its note into ``layout``. The model is the one the
    card can hold, next to HY-MT where it holds both."""
    from PySide6.QtWidgets import QCheckBox, QLabel

    wizard._qwen3_id = wizard._llama_rec.voice or _DEFAULT
    wizard._qwen3_offered = wizard._llama_rec.voice is not None
    wizard._qwen3_ok = False
    wizard._qwen3_check = QCheckBox(tr("Qwen3-ASR for voice recognition"))
    wizard._qwen3_check.clicked.connect(wizard._on_qwen3_toggled)
    wizard._qwen3_note = QLabel()
    wizard._qwen3_note.setWordWrap(True)
    wizard._qwen3_note.setStyleSheet(f"color: {wizard._p['muted']};")
    layout.addWidget(wizard._qwen3_check)
    layout.addWidget(wizard._qwen3_note)


def _unserved(wizard) -> bool:
    from vrcc.core.languages import LANGUAGES
    from vrcc.gui import firstrun_languages

    spec = WHISPER_MODELS[wizard._qwen3_id]
    for display in firstrun_languages.checked_spoken(wizard):
        lang = LANGUAGES.get(display)
        if lang is not None and not model_prompts.covers(spec, lang.whisper):
            return True
    return False


def _note(wizard) -> str:
    spec = WHISPER_MODELS[wizard._qwen3_id]
    return tr(
        "Apache-2.0. Downloads {size}, plus a helper program ({server}) "
        "unless VRCC already has it.",
        size=fmt_size(spec.size_mb), server=fmt_size(server_mb()),
    )


def state(wizard) -> str:
    """hidden: no card this build can use, or one without room for it (nothing
    to say about a machine that cannot run it). cpu: runnable, but Run on is
    CPU. blocked: runnable, but not for the languages ticked."""
    if not wizard._qwen3_offered:
        return HIDDEN
    if wizard._cpu_chosen():
        return CPU
    if _unserved(wizard):
        return BLOCKED
    return OK


def _reason(wizard) -> str | None:
    if state(wizard) == BLOCKED:
        return tr(WHISPER_MODELS[wizard._qwen3_id].language_note)
    return None


def sync(wizard) -> None:
    """Show, enable, tick and word the option for the current device and
    ticks. The default is ticked while the option can run, until the user
    unticks it."""
    current = state(wizard)
    wizard._qwen3_ok = current == OK
    apply_state(
        wizard._qwen3_check, wizard._qwen3_note, current, _note(wizard),
        _reason(wizard), "qwen3" in wizard._declined,
    )


def chosen(wizard) -> str | None:
    """The Qwen3-ASR id when the option is ticked and usable."""
    ok = wizard._qwen3_ok and wizard._qwen3_check.isChecked()
    return wizard._qwen3_id if ok else None


def set_live(wizard, enabled: bool) -> None:
    """Freeze the option while a download runs; handing it back goes through
    :func:`sync` so a failed download does not enable an unusable box."""
    if enabled:
        sync(wizard)
    else:
        wizard._qwen3_check.setEnabled(False)
