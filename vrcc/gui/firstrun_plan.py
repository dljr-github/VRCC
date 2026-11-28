"""What the first-run wizard is about to download, in words.

Split out of :mod:`vrcc.gui.firstrun` for the 500-line cap. Functions take the
wizard, the way :mod:`vrcc.gui.firstrun_languages` does.

Everything here is a pure read of the wizard's current state: the plan is
recomputed on every device change and every language tick, so nothing in this
module creates a widget or writes to config.
"""

from __future__ import annotations

from vrcc.core import hardware
from vrcc.gui import firstrun_qwen3
from vrcc.gui.model_labels import fmt_size, mt_display_name, whisper_display_name
from vrcc.i18n import tr
from vrcc.stt.registry import WHISPER_MODELS
from vrcc.translate.registry import MT_MODELS

__all__ = [
    "backup_mt", "backup_voice", "pending_mb", "summary_lines", "voice_device_note",
]

# The proven engines the app hands over to when a llama.cpp one fails
# (vrcc.core.engine_fallback). A backup must be one of these, or the hand-over
# would not find it on disk.
_BACKUP_VOICE = ("large-v3-turbo", "small")
_BACKUP_MT = (
    "nllb-1.3B-int8", "nllb-600M-int8", "nllb-3.3B-int8",
    "m2m100-1.2B-int8", "m2m100-418M-int8",
)


def backup_voice(wizard) -> str | None:
    """The proven voice model fetched beside Qwen3-ASR, so a llama.cpp failure
    has something to fall back to. ``None`` when the plan is not llama.cpp."""
    if not WHISPER_MODELS[wizard.voice_model].uses_llama_server:
        return None
    rec = wizard.recommended_whisper
    return rec if rec in _BACKUP_VOICE else "small"


def backup_mt(wizard) -> str | None:
    """The proven translator fetched beside HY-MT1.5."""
    if not wizard._translation_enabled():
        return None
    if not MT_MODELS[wizard.mt_model].uses_llama_server:
        return None
    rec = wizard.recommended_mt
    return rec if rec in _BACKUP_MT else "nllb-600M-int8"


def pending_mb(wizard) -> int:
    """Megabytes the plan still has to fetch.

    Models the download manager already reports present are left out. "Choose
    existing models" can fetch either half of the plan and come back with the
    wizard still open, and quoting the whole plan there names a download that is
    mostly done. The llama-server is counted once however many llama.cpp
    models are pending.
    """
    total = 0
    server = False
    for voice in filter(None, (wizard.voice_model, backup_voice(wizard))):
        spec = WHISPER_MODELS[voice]
        if not wizard._dm.is_whisper_downloaded(voice):
            total += spec.size_mb
            server = server or spec.uses_llama_server
    if wizard._translation_enabled():
        for mt in filter(None, (wizard.mt_model, backup_mt(wizard))):
            spec = MT_MODELS[mt]
            if not wizard._dm.is_mt_downloaded(spec):
                total += spec.size_mb
                server = server or spec.uses_llama_server
    return total + (firstrun_qwen3.server_mb() if server else 0)


def voice_device_note(wizard) -> str | None:
    """Why the GPU choice leaves the voice model on the processor, when it does.

    GPU writes ``stt.device = "auto"``, and under "auto" the onnxruntime voice
    models resolve to the processor even on a usable card
    (:func:`vrcc.core.hardware.resolved_device`, which is asked here rather than
    guessed from the backend). Without this line Settings reads "Auto: using
    your processor" straight after the user picked GPU, and neither screen says
    why. The translation model still runs on the card, so the GPU segment is not
    greyed.
    """
    if wizard._cpu_chosen():
        return None
    index = wizard._store.config.stt.device_index
    if hardware.resolved_device("auto", index, wizard.voice_model) != "cpu":
        return None
    return tr(
        "{label} runs on your processor either way. It is about as fast there "
        "and leaves your graphics card free for VRChat.",
        label=whisper_display_name(wizard.voice_model),
    )


def _cpu_tier_label() -> str:
    """Detected-line label for the "cpu" tier. That tier also covers a visible
    CUDA device this install cannot drive (no loadable cuBLAS), where "no
    graphics card" would be plainly false."""
    if hardware.cuda_device_count() > 0:
        return tr("graphics card that this version cannot use, using your processor")
    return tr("no graphics card, using your processor")


def _tier_label(tier: str) -> str:
    return {
        "gpu_high": tr("fast graphics card"),
        "gpu_low": tr("graphics card"),
        "cpu": _cpu_tier_label(),
    }[tier]


def summary_lines(wizard) -> list[str]:
    """The Detected / Speech / Translation / Total block, ready to join."""
    whisper = WHISPER_MODELS[wizard.voice_model]
    lines = [
        tr("Detected: {tier}", tier=_tier_label(wizard.tier)), "",
        tr("Speech: {label} ({size})",
           label=whisper_display_name(wizard.voice_model),
           size=fmt_size(whisper.size_mb)),
    ]
    note = voice_device_note(wizard)
    if note is not None:
        lines.append(note)
    if wizard._translation_enabled():
        mt = MT_MODELS[wizard.mt_model]
        lines.append(tr("Translation: {label} ({size})",
                        label=mt_display_name(mt.id), size=fmt_size(mt.size_mb)))
    voice_backup = backup_voice(wizard)
    if voice_backup:
        lines.append(tr(
            "Backup voice model: {name} ({size}). Used only if the new voice "
            "model cannot run.",
            name=whisper_display_name(voice_backup),
            size=fmt_size(WHISPER_MODELS[voice_backup].size_mb),
        ))
    mt_backup = backup_mt(wizard)
    if mt_backup:
        lines.append(tr(
            "Backup translation model: {name} ({size}). Used only if the new "
            "translation model cannot run.",
            name=mt_display_name(mt_backup),
            size=fmt_size(MT_MODELS[mt_backup].size_mb),
        ))
    lines.append("")
    lines.append(tr("Total download: {size}", size=fmt_size(pending_mb(wizard))))
    return lines
