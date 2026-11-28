"""Which part of a llama.cpp download a progress event belongs to.

The download manager publishes the model files and then the llama-server build
under one model id, each as its own byte count starting from zero. Shown as one
bar the percentage would run to 100, drop, and run again, so the Models window
labels the phase instead.
"""

from __future__ import annotations

from pathlib import Path

from vrcc.i18n import tr
from vrcc.translate import llm_proc

MODEL, SERVER = "model", "server"


def initial_phase(dm, kind: str, spec) -> str:
    """The first phase a download of ``spec`` will report.

    Server only when the model files are already on disk. Anything this cannot
    tell (a fake manager, an unreadable folder) starts at the model files.
    """
    models_dir = getattr(dm, "models_dir", None)
    if models_dir is None:
        return MODEL
    try:
        if kind == "mt":
            present = llm_proc.find_gguf(spec, Path(models_dir)) is not None
        else:
            present = not spec.missing_files(dm.whisper_model_dir(spec.id))
    except (AttributeError, OSError):
        return MODEL
    return SERVER if present else MODEL


class PhaseTracker:
    """Follows the byte stream of one download and names its current phase."""

    def __init__(self, phase: str = MODEL) -> None:
        self.phase = phase
        self._downloaded = 0
        self._total = 0

    def feed(self, downloaded: int, total: int) -> bool:
        """Record an event; True when it opened the server phase."""
        moved = False
        if self.phase == MODEL and self._total > 0:
            finished = self._downloaded >= self._total
            restarted = downloaded < self._downloaded
            if restarted or (finished and total != self._total):
                self.phase = SERVER
                moved = True
        self._downloaded = downloaded
        self._total = total
        return moved


def status_text(name: str, phase: str | None) -> str:
    """The footer line while ``name`` downloads; ``phase`` is None for a model
    with a single stream."""
    wait = tr(
        "A big model can take several minutes. "
        "A download cannot be stopped once it starts, so Close and "
        "the other buttons wait until this one finishes."
    )
    if phase is None:
        return tr("Downloading {name}.", name=name) + " " + wait
    part = tr("llama.cpp server") if phase == SERVER else tr("model files")
    return tr("Downloading {name}: {part}.", name=name, part=part) + " " + wait
