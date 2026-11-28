"""The first-run wizard's "Recommended for your PC" choice.

Qwen3-ASR (voice) and HY-MT1.5 (translation) run through llama.cpp on an NVIDIA
card. Where the card can hold them they are pre-selected as one tick, with an
Advanced expander for ticking either on its own. Where they cannot run the
section stays hidden and the plan is the proven pair, with no warning.

The per-model rules live in :mod:`vrcc.gui.firstrun_qwen3` and
:mod:`vrcc.gui.firstrun_hymt`; this module holds what they share: the card
probe, the user's declines, and the master tick. Functions take the wizard, the
way :mod:`vrcc.gui.firstrun_languages` does.
"""

from __future__ import annotations

from vrcc.gui import firstrun_hymt, firstrun_qwen3
from vrcc.gui.firstrun_option import BLOCKED, CPU, OK, cpu_tip, recommendation
from vrcc.i18n import tr

__all__ = [
    "add_section", "chosen_mt", "chosen_voice", "note_choice", "set_live", "sync",
]

def chosen_voice(wizard) -> str | None:
    return firstrun_qwen3.chosen(wizard)


def chosen_mt(wizard) -> str | None:
    return firstrun_hymt.chosen(wizard)


def _states(wizard) -> dict[str, str]:
    return {
        "qwen3": firstrun_qwen3.state(wizard),
        "hymt": firstrun_hymt.state(wizard),
    }


def _reason(voice: bool, translation: bool) -> str:
    if voice and translation:
        return tr(
            "Qwen3-ASR for your voice and HY-MT1.5 for translation. They run "
            "on your NVIDIA graphics card."
        )
    if voice:
        return tr(
            "Qwen3-ASR for your voice. It runs on your NVIDIA graphics card."
        )
    return tr(
        "HY-MT1.5 for translation. It runs on your NVIDIA graphics card."
    )


def add_section(wizard, root) -> None:
    """Build the master tick, its reason line and the Advanced expander."""
    from PySide6.QtWidgets import QCheckBox, QLabel, QPushButton, QVBoxLayout, QWidget

    wizard._declined = set()
    wizard._llama_rec = recommendation(wizard)
    wizard._accurate_check = QCheckBox(tr("Recommended for your PC"))
    wizard._accurate_check.clicked.connect(lambda on: _on_master(wizard, on))
    wizard._accurate_note = QLabel()
    wizard._accurate_note.setWordWrap(True)
    wizard._accurate_note.setStyleSheet(f"color: {wizard._p['muted']};")
    wizard._advanced_btn = QPushButton(tr("Advanced"))
    wizard._advanced_btn.setCheckable(True)
    wizard._advanced_btn.setFlat(True)
    wizard._advanced_box = QWidget()
    inner = QVBoxLayout(wizard._advanced_box)
    inner.setContentsMargins(16, 0, 0, 0)
    wizard._advanced_box.setVisible(False)
    wizard._advanced_btn.toggled.connect(wizard._advanced_box.setVisible)
    firstrun_qwen3.add_option(wizard, inner)
    firstrun_hymt.add_option(wizard, inner)
    if firstrun_hymt.licence_restricted():
        wizard._declined.add("hymt")
    for widget in (
        wizard._accurate_check, wizard._accurate_note, wizard._advanced_btn,
        wizard._advanced_box,
    ):
        root.addWidget(widget)


def note_choice(wizard, key: str, on: bool) -> None:
    """Record that the user ticked or unticked an option, so a later sync
    keeps their answer instead of restoring the default."""
    (wizard._declined.discard if on else wizard._declined.add)(key)


def _on_master(wizard, on: bool) -> None:
    states = _states(wizard)
    for key, box in (("qwen3", wizard._qwen3_check), ("hymt", wizard._hymt_check)):
        if states[key] != OK or (key == "hymt" and firstrun_hymt.licence_restricted()):
            continue
        box.setChecked(on)
        note_choice(wizard, key, on)
    wizard._refresh_plan()


def sync(wizard) -> None:
    """Re-derive every option and the master tick for the current device,
    languages, target and translate tick."""
    firstrun_qwen3.sync(wizard)
    firstrun_hymt.sync(wizard)
    states = _states(wizard)
    offered = [k for k, s in states.items() if s == OK]
    if firstrun_hymt.licence_restricted():
        offered = [k for k in offered if k != "hymt"]
    blocked_by_cpu = CPU in states.values()
    visible = bool(offered) or blocked_by_cpu
    wizard._accurate_check.setVisible(visible)
    wizard._accurate_note.setVisible(visible)
    advanced = visible or any(s == BLOCKED for s in states.values())
    wizard._advanced_btn.setVisible(advanced)
    wizard._advanced_box.setVisible(advanced and wizard._advanced_btn.isChecked())
    if not visible:
        wizard._accurate_check.setChecked(False)
        return
    boxes = {"qwen3": wizard._qwen3_check, "hymt": wizard._hymt_check}
    wizard._accurate_check.setEnabled(bool(offered))
    wizard._accurate_check.setChecked(
        bool(offered) and all(boxes[k].isChecked() for k in offered)
    )
    if offered:
        wizard._accurate_note.setText(
            _reason("qwen3" in offered, "hymt" in offered)
        )
        wizard._accurate_check.setToolTip("")
    else:
        wizard._accurate_note.setText(cpu_tip())
        wizard._accurate_check.setToolTip(cpu_tip())


def set_live(wizard, enabled: bool) -> None:
    """Freeze the section while a download runs and hand it back through
    :func:`sync`, so a failed download does not enable an unusable box."""
    wizard._advanced_btn.setEnabled(True)
    if enabled:
        sync(wizard)
        return
    for box in (wizard._accurate_check, wizard._qwen3_check, wizard._hymt_check):
        box.setEnabled(False)
