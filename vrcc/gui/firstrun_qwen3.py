"""The first-run wizard's opt-in Qwen3-ASR voice model.

Split out of :mod:`vrcc.gui.firstrun` for the 500-line cap. Functions take the
wizard, the way :mod:`vrcc.gui.firstrun_languages` does.

Qwen3-ASR is experimental, so the recommender never picks it. The checkbox here
only swaps the voice model of an otherwise unchanged plan, and only on a
machine where the model can run: a card the pinned CUDA build supports, and
enough memory left for it next to VRChat. The wizard offers no translation
model of this family.
"""

from __future__ import annotations

from vrcc.download import manager
from vrcc.gui import model_fit, model_prompts
from vrcc.gui.model_labels import fmt_size
from vrcc.i18n import tr
from vrcc.stt.registry import WHISPER_MODELS
from vrcc.translate import llm_release

__all__ = ["add_option", "chosen", "server_mb", "set_live", "sync"]

# Largest first: the 1.7B is the one worth offering, the 0.6B only where the
# card cannot hold it.
_CANDIDATES = ("qwen3-asr-1.7b-q8", "qwen3-asr-0.6b-q8")


def server_mb() -> int:
    return round(llm_release.variant_bytes("cuda") / 1_000_000)


def _card_usable(wizard) -> bool:
    probe = getattr(wizard._dm, "_cuda_probe", None) or manager._cuda_eligible
    return bool(probe())


def _fit(wizard) -> tuple[str, str | None]:
    """The model to offer and why it does not fit the card, if it does not."""
    cfg = wizard._store.config.stt
    first_warning = None
    for model_id in _CANDIDATES:
        warning = model_fit.vram_warning(
            WHISPER_MODELS[model_id].size_mb, "auto", model_id,
            cfg.device_index, cfg.compute_type,
        )
        if warning is None:
            return model_id, None
        first_warning = first_warning or warning
    return _CANDIDATES[0], first_warning


def add_option(wizard, root) -> None:
    """Build the checkbox and its note. Both stay hidden on a machine that
    cannot run the model at all."""
    from PySide6.QtWidgets import QCheckBox, QLabel

    wizard._qwen3_id, wizard._qwen3_fit = _fit(wizard)
    wizard._qwen3_card = _card_usable(wizard)
    wizard._qwen3_ok = False
    wizard._qwen3_check = QCheckBox(tr("Use Qwen3-ASR for voice recognition (experimental)"))
    wizard._qwen3_check.toggled.connect(wizard._on_qwen3_toggled)
    wizard._qwen3_note = QLabel()
    wizard._qwen3_note.setWordWrap(True)
    wizard._qwen3_note.setStyleSheet(f"color: {wizard._p['muted']};")
    root.addWidget(wizard._qwen3_check)
    root.addWidget(wizard._qwen3_note)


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
        "Experimental, Apache-2.0. Needs an NVIDIA graphics card. "
        "Downloads {size}, plus the llama.cpp server ({server}) unless VRCC "
        "already has it.",
        size=fmt_size(spec.size_mb), server=fmt_size(server_mb()),
    )


def sync(wizard) -> None:
    """Show, enable and word the option for the current ticks. A tick that
    stops being servable is cleared rather than left checked and disabled."""
    check = wizard._qwen3_check
    visible = wizard._qwen3_card
    reason = None
    if visible:
        reason = wizard._qwen3_fit
        if reason is None and _unserved(wizard):
            reason = tr(WHISPER_MODELS[wizard._qwen3_id].language_note)
    check.setVisible(visible)
    wizard._qwen3_note.setVisible(visible)
    wizard._qwen3_ok = visible and reason is None
    check.setEnabled(wizard._qwen3_ok)
    if reason is not None and check.isChecked():
        check.blockSignals(True)
        check.setChecked(False)
        check.blockSignals(False)
    wizard._qwen3_note.setText(reason if reason is not None else _note(wizard))
    check.setToolTip(reason or "")


def chosen(wizard) -> str | None:
    """The Qwen3-ASR id when the option is ticked and usable."""
    ok = wizard._qwen3_ok and wizard._qwen3_check.isChecked()
    return wizard._qwen3_id if ok else None


def set_live(wizard, enabled: bool) -> None:
    """Freeze the option while a download runs, and hand it back through
    :func:`sync` so a failed download does not enable an unusable box."""
    if enabled:
        sync(wizard)
    else:
        wizard._qwen3_check.setEnabled(False)
