"""Application composition root: build the engine stack, load models, run the GUI.

Wires the individually-tested components into one app, split so the wiring is
testable without a display: build_engine_stack, EngineLoader and _Reloader are
Qt-free; :func:`run` is the only Qt-aware entry point.
"""

from __future__ import annotations

import logging
import os

from vrcc import __version__
from vrcc.audio.source import MicSource
from vrcc.core import calibrate, hardware
from vrcc.core.bus import EventBus
from vrcc.core.config import ConfigStore, default_paths
from vrcc.core.engine_stack import (
    apply_hear_others,
    build_engine_stack,
    start_hear_others_guarded,
)
from vrcc.core.events import AppError
from vrcc.core.live_apply import LiveApply
from vrcc.core.logs import log_engine_states, setup_logging
from vrcc.core.pipeline import Pipeline
from vrcc.core.reloading import _FAILED, EngineLoader, _Reloader, _status_after_swap
from vrcc.core.startup import (
    default_source_language as _default_source_language,
    models_ready as _models_ready,
    resolve_audio_device as _resolve_audio_device,
)
from vrcc.core.updates import UpdateChecker
from vrcc.download.manager import DownloadManager
from vrcc.gui.window_swap import _swap_main_window
from vrcc.i18n import tr
from vrcc.osc.mutesync import MuteSync
from vrcc.osc.vrchat_detect import VrchatDetector
from vrcc.stt import create_stt_engine
from vrcc.translate import create_mt_engine
from vrcc.translate.registry import MT_MODELS

logger = logging.getLogger("vrcc.app")


def _make_source_with_denoise(config, device_cfg: str) -> MicSource:
    from vrcc.audio.denoise import Denoiser

    denoiser = Denoiser()
    denoiser.configure(config.audio.denoise_enabled, config.audio.denoise_strength)
    return MicSource(_resolve_audio_device(device_cfg), denoiser=denoiser)


def _retire_failed_engines(failed_kinds, loaded: dict, startup_ids: dict, pipeline) -> None:
    """Mark each engine kind that failed at startup, and unhook a dead
    translator from every consumer of it.

    Marking it lets re-picking the SAME configured model in Settings run a real
    swap instead of no-opping into the startup-dead engine, since the reloader
    was seeded from config.

    Unhooking matters because captions now start without the translator: the
    engine object is still installed after its ``load()`` raised, ``mt_active``
    still reads True, and every utterance would raise inside ``translate()``
    and flash "the original text was sent instead" for the rest of the session.

    Both are guarded on the kind still being on its startup id. One engine can
    fail seconds before the other finishes loading, and a user swap won inside
    that window must keep the live engine it installed.
    """
    for kind in failed_kinds:
        if loaded.get(kind) != startup_ids[kind]:
            continue
        loaded[kind] = _FAILED
        if kind == "mt":
            pipeline.set_mt(None)


def _start_pipeline_guarded(pipeline: Pipeline, bus: EventBus) -> bool:
    """Start the capture pipeline, turning a failure (usually the mic refusing
    to open) into an ``AppError("MIC_OPEN_FAILED")`` instead of an unhandled
    exception dying inside a Qt slot. Returns whether capture started; Qt-free."""
    try:
        pipeline.start()
        return True
    except Exception as exc:  # noqa: BLE001 -- any capture failure must surface, not crash
        logger.exception("pipeline failed to start (could not open the microphone?)")
        bus.publish(
            AppError(
                "MIC_OPEN_FAILED",
                "Could not open the microphone. Check Settings > Audio",
                detail=str(exc),
            )
        )
        return False


def run(
    portable: bool = False,
    verbose: bool = False,
    guard=None,
    paths=None,
    store=None,
    progress=None,
) -> int:
    """Launch the GUI app. Returns the process exit code.

    ``paths``, ``store`` and ``progress`` let boot() hand over what it already
    built: setup_logging opens a fresh file handler on every call, so calling
    it again here would duplicate every log record, and a second ConfigStore
    would leave this run closing over a different store than boot themed the
    panel from.
    """
    if paths is None:
        paths = default_paths(portable)
        setup_logging(paths.logs_dir, verbose)
        logger.info("VRCC starting (portable=%s)", portable)

    if store is None:
        store = ConfigStore(paths.config_file)
        store.load()
        for warning in store.load_warnings:
            logger.warning("config: %s", warning)

    # Deliberately ahead of any window: the first-run wizard (below, when
    # models_ready() is False) reads can_run_cuda() for its device
    # recommendation, and that probe caches its result for the process, so
    # calling it before the nvidia wheel DLL dirs are registered pins a
    # wheels-only GPU install to CPU for the rest of the run (see
    # hardware._cublas_available). In-situ cost on this machine, warm OS
    # cache, onnxruntime already imported by this point: 0.079-0.080s over
    # three runs, all DLL work, no import left to pay -- too small to chase a
    # deferral that would have to outrace EngineLoader's background thread,
    # which calls resolve() the moment it starts.
    hardware.setup_cuda_dlls()

    # Qt imports are deliberately lazy so this module (and build_engine_stack /
    # EngineLoader) stay importable and testable without a display.
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

    app = QApplication.instance() or QApplication([])

    from vrcc.gui.raise_window import install_raise_watch

    if guard is not None:
        install_raise_watch(app, guard)
    # The UI language must apply before any GUI module builds a widget
    # (translated strings are read at construction).
    from vrcc.i18n.qt import apply_ui_language, system_locale_preference

    apply_ui_language(app, store.config.gui.ui_language)

    if store.missing_on_load:
        # First launch only: pre-select the OS display language as the caption
        # language (the wizard shows it). Never fires for an existing config.
        _default_source_language(store.config, system_locale_preference())

    from vrcc.gui.bridge import BusBridge
    from vrcc.gui.firstrun import FirstRunWizard
    from vrcc.gui.main_window import MainWindow
    from vrcc.gui.models_dialog import ModelsDialog
    from vrcc.gui.settings import SettingsDialog
    from vrcc.gui.setup_check import start as start_setup_check
    from vrcc.gui.style import apply_font_scale, apply_theme_guarded

    apply_theme_guarded(app, store.config.gui.theme, store.config.gui.font_scale)
    apply_font_scale(app, store.config.gui.font_scale)

    bus = EventBus()
    log_engine_states(bus)
    bridge = BusBridge(bus)
    # One-shot daemon-thread checker; no teardown. Built before make_window
    # so the manual "Check for updates" callback it closes over is ready by
    # the time window = make_window() runs, below.
    updater = UpdateChecker(bus, __version__)
    dm = DownloadManager(
        paths.models_dir, bus, lambda: store.config.translate.llm_server_path
    )

    if not _models_ready(store.config, dm):
        wizard = FirstRunWizard(store, dm, bridge)
        if progress is not None:
            # The wizard is app-modal; a boot panel still open behind it
            # would sit there uselessly until the wizard closes.
            progress.close()
        if wizard.exec() != QDialog.DialogCode.Accepted:
            logger.info("first-run wizard cancelled; exiting")
            bridge.detach()
            store.save_now()
            return 0
    else:
        # An install that already has its models never opens the wizard, which
        # is the only other thing that probes. Without this the machine speed
        # stays unmeasured for exactly the upgrading users, and every surface
        # that reads it silently ranks them at reference speed.
        calibrate.cached_factor(store.config)

    stack = build_engine_stack(store, bus, paths)

    # Flipped once _start_pipeline_guarded succeeds; _status_after_swap reads
    # it so a green swap never claims "Capturing" over a never-started pipeline.
    pipeline_started = [False]

    class _Starter(QObject):
        """Marshals the loader-thread completion onto the GUI thread, then
        starts the I/O services and (on success) the capture pipeline."""

        done = Signal(bool)

        def __init__(self) -> None:
            super().__init__()
            self.done.connect(self._on_done)

        def _on_done(self, success: bool) -> None:
            stack.chatbox.start()
            if stack.mute is not None:
                stack.mute.start()
            try:
                self._finish_startup(success)
            finally:
                # The engines were the loader's until here; run the swaps
                # Settings asked for during startup now that each engine has a
                # single caller again. After the failure seeding, so a replayed
                # swap in flight is never stamped _FAILED underneath.
                for kind, force in sorted(startup_deferred.items()):
                    reloader.request(kind, _target_for(kind), force=force)
                startup_deferred.clear()

        def _finish_startup(self, success: bool) -> None:
            # Mark each dead kind so re-picking the SAME configured model in
            # Settings runs a real swap instead of no-opping into the
            # startup-dead engine (the reloader was seeded from config). One
            # engine can fail seconds before the other finishes loading, so
            # guard against a user swap won inside that window: only seed a
            # kind still on its startup id, and never paint a red status over a
            # capture the swap already started. Runs for a dead translator too,
            # which no longer stops capture, so re-picking it still swaps.
            _retire_failed_engines(
                loader.failed_kinds, reloader._loaded, startup_ids, stack.pipeline
            )
            if not success:
                logger.warning(
                    "voice model failed to load; capture not started "
                    "(open Models to re-download, then restart)"
                )
                if not pipeline_started[0]:
                    # Only the voice model reaches here now, so name it: a dead
                    # translator no longer stops capture.
                    window.set_capture_status(
                        False, tr("{name} failed to load", name=tr("voice model"))
                    )
                return
            start_hear_others_guarded(stack, store.config, bus)
            if not _start_pipeline_guarded(stack.pipeline, bus):
                # The AppError already flashed the status bar; a dead mic kills
                # the core function, so also say it loudly. App stays up: fix
                # the device in Settings > Audio, then restart.
                window.set_capture_status(False, tr("microphone unavailable"))
                QMessageBox.warning(
                    window,
                    tr("Microphone error"),
                    tr("Could not open the microphone. Check Settings > "
                       "Audio, then restart VRCC."),
                )
                return
            pipeline_started[0] = True
            window.set_capture_status(True)

    class _GuiMarshal(QObject):
        """Runs an arbitrary callable on the GUI thread: the reloader's daemon
        swap thread emits ``run`` with the finish closure and the queued
        connection hops it across (same marshalling pattern as ``_Starter``)."""

        run = Signal(object)

        def __init__(self) -> None:
            super().__init__()
            self.run.connect(lambda fn: fn())

    gui_marshal = _GuiMarshal()

    def _build_engine(kind: str, target_id):
        """Build a fresh, *unloaded* engine for ``target_id`` (+ the id it
        represents) -- exactly what the swap asked for, never a re-read config
        value. ``(None, None)`` when there's nothing to build (a None mt
        target disables translation)."""
        cfg = store.config
        if target_id is None:
            return None, None
        if kind == "stt":
            model_dir = paths.models_dir / "whisper" / target_id
            engine = create_stt_engine(
                cfg.stt, model_dir, bus, model_id=target_id,
                models_dir=paths.models_dir, guarded=True,
                server_path=cfg.translate.llm_server_path,
            )
            return engine, target_id
        spec = MT_MODELS.get(target_id)
        if spec is None:
            return None, None
        return create_mt_engine(spec, paths.models_dir, cfg.translate, bus, guarded=True), spec.id

    def _load_engine(engine) -> None:
        if engine is not None:
            engine.load()
            engine.warm_up()

    def _target_for(kind: str):
        """The id the reloader should end up on for ``kind`` given current
        config. ``mt`` -> ``None`` unless translation is on, the model is known
        AND downloaded (so a None target cleanly disables translation vs
        loading a missing model)."""
        cfg = store.config
        if kind == "stt":
            return cfg.stt.model
        if not cfg.translate.enabled:
            return None
        spec = MT_MODELS.get(cfg.translate.model)
        if spec is None or not dm.is_mt_downloaded(spec):
            return None
        return spec.id

    # The engines the reloader is seeded with at startup. _Starter._on_done
    # compares against these before marking a kind _FAILED, so a user swap
    # completed mid-load is never clobbered by the late failure report.
    startup_ids = {
        "stt": store.config.stt.model,
        "mt": store.config.translate.model if stack.mt is not None else None,
    }

    reloader = _Reloader(
        pipeline=stack.pipeline,
        build=_build_engine,
        load=_load_engine,
        set_swapping=stack.pipeline.set_swapping,
        set_status=lambda ok, reason="": _status_after_swap(
            ok,
            reason,
            started=pipeline_started,
            start=lambda: _start_pipeline_guarded(stack.pipeline, bus),
            set_status=window.set_capture_status,
        ),
        marshal=gui_marshal.run.emit,
        bus=bus,
        loaded=dict(startup_ids),
        loader_alive=lambda: loader.is_alive(),
    )

    # Swap requests that arrive while the startup EngineLoader still owns the
    # engines are held here (kind -> force) and replayed by _Starter._on_done.
    # The reloader's swap thread would otherwise unload() the very object the
    # loader thread is inside load()/warm_up() on; both engines document a
    # single-caller contract. on_model_change/_on_done both run on the GUI
    # thread, so the check-then-defer below cannot race the replay.
    startup_deferred: dict[str, bool] = {}

    def _request_or_defer(kind: str, force: bool) -> None:
        if loader.is_alive():
            startup_deferred[kind] = startup_deferred.get(kind, False) or force
            return
        reloader.request(kind, _target_for(kind), force=force)

    def on_model_change(kind: str) -> None:
        """Settings wrote a live model change (or toggled translate); hot-swap
        it into the running pipeline without a restart."""
        _request_or_defer(kind, force=False)

    def reload_engine(kind: str) -> None:
        """Rebuild an engine for a device/compute/thread change that keeps the
        same model id: forced so the reloader can't no-op on the unchanged id
        (same hot-swap path as a model switch)."""
        _request_or_defer(kind, force=True)

    # Coalesced (mid-swap) requests recompute their target from current config.
    reloader._on_pending = on_model_change

    def open_settings() -> None:
        lang_before = store.config.gui.ui_language
        dlg = SettingsDialog(
            store,
            parent=window,
            download_manager=dm,
            on_model_change=on_model_change,
            apply=live_apply,
        )
        dlg.exec()
        dlg.deleteLater()
        if store.config.gui.ui_language != lang_before:
            # tr() is read at widget construction, so rebuild in the new language.
            rebuild_main_window()
        else:
            # Settings can edit fields the toolbar also shows (source language,
            # profile, translate toggle); re-sync so they don't diverge.
            window.reload_from_config()

    def open_models() -> None:
        dlg = ModelsDialog(dm, bridge, config_store=store, parent=window,
                           release_engines=reloader.release)
        dlg.exec()
        dlg.deleteLater()
        # The Models window edits the spoken languages, and through them
        # stt.source_language, which the toolbar also shows and which decides
        # the language greying. Same re-sync Settings does, for the same field.
        window.reload_from_config()

    def make_window() -> MainWindow:
        return MainWindow(
            bridge,
            store,
            stack.pipeline,
            on_open_settings=open_settings,
            on_open_models=open_models,
            mt_available=stack.mt is not None,
            on_hear_others=lambda _on: apply_hear_others(stack, store.config),
            download_manager=dm,
            on_model_change=on_model_change,
            on_check_updates=lambda: updater.check(announce_no_update=True),
        )

    # Qt-free façade for live Settings changes: the dialog pushes audio/VAD/OSC/
    # engine edits into the running stack with no restart (rebuilds reuse the reloader).
    live_apply = LiveApply(
        pipeline=stack.pipeline,
        segmenter=stack.segmenter,
        chatbox=stack.chatbox,
        bus=bus,
        reload_engine=reload_engine,
        make_source=lambda device_cfg: _make_source_with_denoise(store.config, device_cfg),
        make_mute=lambda: MuteSync(
            store.config.mute_sync, store.config.osc.ip, bus
        ),
        mute=stack.mute,
        heard=stack.heard,
        hear_others=lambda: apply_hear_others(stack, store.config),
    )
    window = make_window()
    window.show()
    if progress is not None:
        # The only close on the path where no wizard ran, so the panel stays
        # up through build_engine_stack and the loader start below rather
        # than vanishing early. close() is idempotent, so this is a no-op on
        # the wizard path, which already closed it above.
        progress.close()

    def rebuild_main_window() -> None:
        nonlocal window
        apply_ui_language(app, store.config.gui.ui_language)
        window = _swap_main_window(window, make_window, detector, live_apply.mute)
        setup_check.set_window(window)

    # Run the driver-floor check before the loader (its flag drives resolve()'s
    # CPU fallback) but after the window subscribes to the bridge, so a
    # DRIVER_TOO_OLD AppError reaches the status bar (delivered synchronously).
    hardware.check_driver_floor(bus)

    starter = _Starter()
    loader = EngineLoader(
        stack.stt, stack.mt, bus, on_complete=starter.done.emit
    )
    loader.start()

    # Passively watch for VRChat's OSCQuery service. All the UI can say from it
    # is that VRChat advertised itself; OSC itself has no delivery ack at all.
    detector = VrchatDetector(bus)
    setup_check = start_setup_check(bus, store, window, detector)
    detector.start()

    if store.config.gui.update_check_enabled:
        updater.check(announce_no_update=False)

    exit_code = 1
    try:
        exit_code = app.exec()
    finally:
        detector.stop()
        setup_check.stop()
        stack.pipeline.stop()
        if stack.heard is not None:
            stack.heard.stop()
        stack.chatbox.stop()
        # Covers both the startup coordinator and one LiveApply built lazily
        # when mute sync was enabled after launch (stack.mute is None then).
        live_apply.stop_mute()
        bridge.detach()
        store.save_now()
        logger.info("VRCC stopped")
        if loader.is_alive():
            # Loader still inside a native model load (no cancellation point).
            # Returning would race interpreter finalization with that native
            # code on a daemon thread (Windows access-violation / hung process).
            # Hard-exit instead: state saved and services stopped above.
            logger.warning(
                "engine loader still running at exit; hard-exiting to avoid "
                "racing interpreter finalization with a native model load"
            )
            logging.shutdown()
            os._exit(int(exit_code))

    return int(exit_code)
