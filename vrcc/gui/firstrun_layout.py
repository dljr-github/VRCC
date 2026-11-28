"""The first-run wizard's frame: a scrolling body over a pinned button row,
and the clamp that keeps the window on the screen.

Split out of :mod:`vrcc.gui.firstrun` for the 500-line cap. At 150% display
scaling a 1366x768 laptop offers about 910x512 logical pixels, which is less
than the wizard's content, so the body scrolls and the buttons never do.
"""

from __future__ import annotations

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QFrame, QScrollArea, QVBoxLayout, QWidget

__all__ = ["available_rect", "fit_to", "shell"]

_WANT_W, _WANT_H = 560, 600
# What the window manager takes beyond the client area: the title bar and the
# borders. Not measurable before the window is shown, so it is reserved.
_FRAME_W, _FRAME_H = 16, 48


def shell(wizard) -> QVBoxLayout:
    """Lay out the dialog as a scroll area plus a footer; return the body
    layout, and leave the footer layout on ``wizard._footer``."""
    outer = QVBoxLayout(wizard)
    outer.setSpacing(10)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.viewport().setAutoFillBackground(False)
    body = QWidget()
    body.setAutoFillBackground(False)
    layout = QVBoxLayout(body)
    layout.setSpacing(14)
    layout.setContentsMargins(0, 0, 8, 0)
    scroll.setWidget(body)
    outer.addWidget(scroll, 1)
    wizard._footer = QVBoxLayout()
    wizard._footer.setSpacing(8)
    outer.addLayout(wizard._footer)
    wizard._scroll = scroll
    return layout


def available_rect() -> QRect:
    screen = QGuiApplication.primaryScreen()
    return screen.availableGeometry() if screen is not None else QRect(0, 0, 1366, 728)


def fit_to(wizard, avail: QRect) -> None:
    """Size and place ``wizard`` inside ``avail``. The wanted size grows with
    the text scale and is clamped to the room; the layout never asks for more
    than a scrolled body and one button row."""
    scale = max(1.0, wizard._scale)
    width = min(round(_WANT_W * scale), avail.width() - _FRAME_W)
    height = min(round(_WANT_H * scale), avail.height() - _FRAME_H)
    wizard.setMaximumSize(avail.width() - _FRAME_W, avail.height() - _FRAME_H)
    wizard.resize(width, height)
    x = avail.left() + (avail.width() - width) // 2
    y = avail.top() + _FRAME_H - _FRAME_W // 2 + (avail.height() - _FRAME_H - height) // 2
    wizard.move(x, y)
