"""Deleting a model from the Models window.

A llama.cpp model's file stays mapped by the running llama-server, and Windows
refuses to remove it, so the active one needs its engine released first or a
plain explanation, never the raw error.
"""

from __future__ import annotations

import logging

from PySide6.QtWidgets import QMessageBox

from vrcc.i18n import tr

logger = logging.getLogger("vrcc.gui.models_dialog")


def warning_text(active: bool, runs_server: bool) -> str:
    if not active:
        return ""
    if runs_server:
        return "\n\n" + tr(
            "This is the model VRCC is currently using. If captions "
            "are running, stop them first, then choose another model "
            "in Settings."
        )
    return "\n\n" + tr(
        "This is the model VRCC is currently using. Captions "
        "stop until you choose another in Settings."
    )


def failure_text(name: str, exc: Exception, runs_server: bool) -> str:
    if runs_server and isinstance(exc, PermissionError):
        return tr(
            "{name} is still in use. Stop captions, or choose another "
            "model in Settings, then delete it again.",
            name=name,
        )
    return tr("Could not delete {name}:\n\n{error}", name=name, error=exc)


def confirm_and_delete(parent, dm, row, active: bool, release_engines=None) -> None:
    """Ask, then delete ``row``'s files. ``release_engines(kind, model_id)`` runs
    first for a llama.cpp model so the file is no longer held open."""
    runs_server = row.spec.uses_llama_server
    body = (
        tr("Delete the downloaded files for {name}?", name=row.display_name)
        + warning_text(active, runs_server)
    )
    reply = QMessageBox.question(
        parent, tr("Delete model"), body,
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    if reply != QMessageBox.StandardButton.Yes:
        return
    try:
        if runs_server and release_engines is not None:
            release_engines(row.kind, row.model_id)
        dm.delete(row.kind, row.model_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("delete failed for %s", row.model_id)
        QMessageBox.warning(
            parent, tr("Delete failed"), failure_text(row.display_name, exc, runs_server)
        )
