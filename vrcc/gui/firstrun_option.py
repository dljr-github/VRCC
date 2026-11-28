"""What the first-run wizard's llama.cpp options share: the card probe, the
four states an option can be in, and how a state is shown.

Kept apart from :mod:`vrcc.gui.firstrun_recommend` so the per-model modules can
use it without importing the module that imports them.
"""

from __future__ import annotations

from vrcc.download import manager
from vrcc.gui import model_fit
from vrcc.i18n import tr

OK, CPU, BLOCKED, HIDDEN = "ok", "cpu", "blocked", "hidden"


def card_usable(wizard) -> bool:
    """Whether the downloader would install the CUDA llama-server here: the
    same probe the manager uses, so the wizard never offers what it would then
    fetch the wrong build for."""
    probe = getattr(wizard._dm, "_cuda_probe", None) or manager._cuda_eligible
    return bool(probe())


def recommendation(wizard) -> model_fit.LlamaRecommendation:
    """Which llama.cpp models the card can hold together next to VRChat, from
    the measured peaks. Asked about the card whatever Run on says, so a CPU
    choice can still say what the GPU choice would offer."""
    index = wizard._store.config.stt.device_index
    return model_fit.recommends_llama_engines(
        "auto", index, cuda_probe=lambda: card_usable(wizard)
    )


def cpu_tip() -> str:
    return tr("Needs your graphics card. Set Run on to GPU to use it.")


def apply_state(check, note, state: str, ok_text: str, reason: str | None,
                declined: bool, preselect: bool = True) -> None:
    """Show, enable, tick and word one option for its current state.

    A tick that stops being allowed is cleared quietly. A user's decline is
    kept, so the default returns when the option becomes allowed again unless
    they had unticked it.
    """
    visible = state != HIDDEN
    check.setVisible(visible)
    note.setVisible(visible)
    check.setEnabled(state == OK)
    want = None
    if state != OK:
        want = False
    elif not declined and preselect and not check.isChecked():
        want = True
    if want is not None and want != check.isChecked():
        check.blockSignals(True)
        check.setChecked(want)
        check.blockSignals(False)
    if state == OK:
        note.setText(ok_text)
        check.setToolTip("")
    elif state == CPU:
        note.setText(cpu_tip())
        check.setToolTip(cpu_tip())
    else:
        note.setText(reason or "")
        check.setToolTip(reason or "")
