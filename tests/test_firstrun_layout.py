"""The first-run wizard fits a small laptop screen: 1366x768 at 100, 125 and 150
percent display scaling (1366x768, 1092x614 and 910x512 logical pixels once the
taskbar is taken), at the default and the largest text size. The body scrolls
and the button row stays inside the available area."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from tests.test_firstrun_qwen3 import qapp  # noqa: F401
from tests.test_firstrun_ui import _FakeDownloadManager, _bridge, _store
from vrcc.core import calibrate, hardware, recommend
from vrcc.gui import firstrun_layout, firstrun_hymt

# Available (work-area) sizes: the screen minus a 40 px taskbar at each scaling.
_AREAS = [(1366, 728), (1092, 574), (910, 472)]


def _wizard(tmp_path, monkeypatch, scale):
    from vrcc.gui.firstrun import FirstRunWizard

    monkeypatch.setattr(firstrun_hymt, "licence_restricted", lambda: False)
    monkeypatch.setattr(recommend, "detect_tier", lambda index=0: "gpu_high")
    monkeypatch.setattr(recommend, "default_device_choice", lambda index=0: "gpu")
    monkeypatch.setattr(calibrate, "cached_factor", lambda cfg, remeasure=False: 1.0)
    monkeypatch.setattr(hardware, "cuda_device_count", lambda: 1)
    monkeypatch.setattr(hardware, "can_run_cuda", lambda: True)
    monkeypatch.setattr(hardware, "total_vram_bytes", lambda index=0: 24 * 1024**3)
    monkeypatch.setattr(_FakeDownloadManager, "_cuda_probe", staticmethod(lambda: True))
    store = _store(tmp_path)
    store.config.gui.font_scale = scale
    bridge = _bridge()
    return FirstRunWizard(store, _FakeDownloadManager(tmp_path / "models"), bridge), bridge


@pytest.fixture
def scaled_app(qapp):  # noqa: F811
    from vrcc.gui.style import apply_theme_guarded

    font, sheet = qapp.font(), qapp.styleSheet()

    def apply(scale):
        scaled = qapp.font()
        scaled.setPointSizeF(font.pointSizeF() * scale)
        qapp.setFont(scaled)
        apply_theme_guarded(qapp, "dark", scale)

    yield apply
    qapp.setFont(font)
    qapp.setStyleSheet(sheet)


@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("area", _AREAS)
def test_buttons_stay_inside_the_available_area(
    qapp, tmp_path, monkeypatch, scaled_app, area, scale  # noqa: F811
):
    from PySide6.QtCore import QPoint, QRect

    scaled_app(scale)
    wiz, bridge = _wizard(tmp_path, monkeypatch, scale)
    rect = QRect(0, 0, *area)
    monkeypatch.setattr(wiz, "_available_rect", lambda: rect)
    try:
        wiz.show()
        qapp.processEvents()
        for button in (wiz._download_btn, wiz._manual_btn, wiz._cancel_btn):
            top_left = button.mapToGlobal(QPoint(0, 0))
            box = QRect(top_left, button.size())
            assert rect.contains(box), (button.text(), box, rect)
        assert rect.contains(wiz.geometry())
        assert wiz.height() <= rect.height()
        viewport = wiz._scroll.viewport().width()
        assert wiz._scroll.widget().minimumSizeHint().width() <= viewport
    finally:
        wiz.close()
        wiz.deleteLater()
        bridge.detach()


def test_the_body_scrolls_when_the_screen_is_short(
    qapp, tmp_path, monkeypatch, scaled_app  # noqa: F811
):
    from PySide6.QtCore import QRect

    scaled_app(2.0)
    wiz, bridge = _wizard(tmp_path, monkeypatch, 2.0)
    rect = QRect(0, 0, 910, 472)
    monkeypatch.setattr(wiz, "_available_rect", lambda: rect)
    try:
        wiz.show()
        qapp.processEvents()
        bar = wiz._scroll.verticalScrollBar()
        assert bar.maximum() > 0
        bar.setValue(bar.maximum())
        assert wiz._download_btn.isVisible()
    finally:
        wiz.close()
        wiz.deleteLater()
        bridge.detach()


def test_fit_to_never_exceeds_the_room(qapp, tmp_path, monkeypatch):  # noqa: F811
    from PySide6.QtCore import QRect

    wiz, bridge = _wizard(tmp_path, monkeypatch, 1.0)
    try:
        small = QRect(100, 50, 640, 400)
        firstrun_layout.fit_to(wiz, small)
        assert wiz.width() <= small.width()
        assert wiz.height() <= small.height()
        assert small.contains(wiz.geometry())
    finally:
        wiz.deleteLater()
        bridge.detach()
