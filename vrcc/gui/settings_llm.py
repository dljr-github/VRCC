"""Settings, Translation: the llama-server path for the llama.cpp models.

Shown while the picked translation or voice model runs through llama-server
or a path is set. The status line names the build the engine would start.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vrcc.i18n import tr
from vrcc.stt.registry import WHISPER_MODELS
from vrcc.translate import llm_proc
from vrcc.translate.registry import MT_MODELS

if TYPE_CHECKING:
    from vrcc.gui.settings import SettingsDialog


def _uses_server(models: dict, model_id) -> bool:
    spec = models.get(model_id)
    return spec is not None and spec.uses_llama_server


def add_server_row(dlg: "SettingsDialog", form) -> QWidget:
    """Add the row to ``form`` and return it (hidden unless an llm model is
    picked or a path is set). A path that resolves, or an empty field, is
    written to ``translate.llm_server_path`` and applies the next time the
    model loads."""
    box = QWidget()
    col = QVBoxLayout(box)
    col.setContentsMargins(0, 0, 0, 0)
    line = QHBoxLayout()
    edit = QLineEdit(dlg._cfg.translate.llm_server_path)
    edit.setPlaceholderText(tr("Auto"))
    edit.setToolTip(
        tr(
            "The llama-server program that runs the HY-MT and Qwen3-ASR models. "
            "Leave it empty to use the one that came with the app or the Models "
            "window download."
        )
    )
    edit.setAccessibleName(tr("llama-server path"))
    browse = QPushButton(tr("Browse…"))
    browse.setAccessibleName(tr("Browse for llama-server"))
    browse.setToolTip(tr("Choose the llama-server program on this computer."))
    line.addWidget(edit, 1)
    line.addWidget(browse)
    status = QLabel()
    status.setWordWrap(True)
    status.setStyleSheet(dlg._muted_style)
    col.addLayout(line)
    col.addWidget(status)

    def models_dir():
        manager = getattr(dlg, "_download_manager", None)
        return getattr(manager, "models_dir", None) or "."

    def refresh() -> None:
        llm_proc.clear_server_cache()
        typed = llm_proc.clean_server_path(edit.text())
        found = llm_proc.find_servers(typed, models_dir())
        if found:
            text, style = tr("Using {path}", path=str(found[0])), dlg._muted_style
        elif typed:
            text, style = (
                tr("No file at that path. Browse to llama-server, or clear the field."),
                dlg._warn_style,
            )
        else:
            text, style = (
                tr("Not found. Download the model in the Models window or browse to it."),
                dlg._muted_style,
            )
        status.setText(text)
        status.setStyleSheet(style)

    debounce = QTimer(box)
    debounce.setSingleShot(True)
    debounce.setInterval(250)
    debounce.timeout.connect(refresh)

    def pick() -> None:
        path, _ = QFileDialog.getOpenFileName(
            dlg, tr("Choose llama-server"), edit.text(), "llama-server*"
        )
        if path:
            edit.setText(path)

    def store(text: str) -> None:
        # The setting is persisted as typed. A path that does not resolve makes
        # the llama.cpp models read as not downloaded and reopens the first-run
        # wizard, so only a path that resolves, or a cleared field, is saved.
        if dlg._loading:
            return
        path = llm_proc.clean_server_path(text)
        if path and not Path(path).expanduser().is_file():
            return
        dlg._cfg.translate.llm_server_path = path
        dlg._changed()

    edit.textChanged.connect(store)
    edit.textChanged.connect(lambda _t: debounce.start())
    browse.clicked.connect(pick)

    combo = dlg._translate_model_combo
    voice = dlg._model_combo

    def sync_visibility() -> None:
        # A stored path that no longer resolves hides the llama.cpp models from
        # the model lists, and without the row it could not be corrected.
        shown = (
            _uses_server(MT_MODELS, combo.currentData())
            or _uses_server(WHISPER_MODELS, voice.currentData())
            or bool(llm_proc.clean_server_path(edit.text()))
        )
        box.setVisible(shown)
        label = form.labelForField(box)
        if label is not None:
            label.setVisible(shown)

    form.addRow(tr("llama-server"), box)
    combo.currentIndexChanged.connect(lambda _i: sync_visibility())
    voice.currentIndexChanged.connect(lambda _i: sync_visibility())
    refresh()
    sync_visibility()
    return box
