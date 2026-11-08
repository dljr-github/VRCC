"""Settings, Translation: the llama-server path for the llama.cpp models.

Shown only while the picked translation or voice model runs through
llama-server. The status line names the build the engine would start.
"""

from __future__ import annotations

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
    picked). Edits write ``translate.llm_server_path`` and apply the next time
    the model loads."""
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
    browse = QPushButton(tr("Browse…"))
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
        found = llm_proc.find_servers(edit.text().strip(), models_dir())
        status.setText(
            tr("Using {path}", path=str(found[0]))
            if found
            else tr("Not found. Download the model in the Models window or browse to it.")
        )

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

    dlg._bind_line(edit, dlg._cfg.translate, "llm_server_path")
    edit.textChanged.connect(lambda _t: debounce.start())
    browse.clicked.connect(pick)

    combo = dlg._translate_model_combo
    voice = dlg._model_combo

    def sync_visibility() -> None:
        shown = _uses_server(MT_MODELS, combo.currentData()) or _uses_server(
            WHISPER_MODELS, voice.currentData()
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
