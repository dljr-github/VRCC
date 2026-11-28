"""FallbackEngine: captions continue on the proven engine when a llama.cpp
engine fails to load, fails to warm up, or dies while running. Fake engines and
fake processes only; no server, no model."""

from __future__ import annotations

import urllib.error

import pytest

from vrcc.core.bus import EventBus
from vrcc.core.config import SttConfig, TranslateConfig
from vrcc.core.engine_fallback import (
    MAX_CONSECUTIVE_TIMEOUTS,
    NOTICE_CODES,
    FallbackEngine,
    HoldFailures,
    proven_mt_id,
    proven_stt_id,
)
from vrcc.core.events import AppError, EngineStateChanged
from vrcc.stt import create_stt_engine
from vrcc.translate import create_mt_engine, llm_proc
from vrcc.translate.llm_engine import LlmTranslateEngine
from vrcc.translate.registry import MT_MODELS


class Engine:
    """Records calls; raises what it is told to."""

    def __init__(self, name, *, load=None, warm=None, call=None, alive=True):
        self.name = name
        self.load_error, self.warm_error, self.call_error = load, warm, call
        self.alive = alive
        self.calls = []
        self.unloads = 0

    def load(self):
        self.calls.append("load")
        if self.load_error:
            raise self.load_error

    def warm_up(self):
        self.calls.append("warm_up")
        if self.warm_error:
            raise self.warm_error

    def unload(self):
        self.unloads += 1

    def server_running(self):
        return self.alive

    def transcribe(self, samples, detect_language=False):
        self.calls.append("call")
        if self.call_error:
            raise self.call_error
        return f"{self.name}:{samples}"

    def translate(self, text, src, targets):
        return self.transcribe(text)


class Recorder:
    def __init__(self, bus):
        self.errors, self.states = [], []
        bus.subscribe(AppError, self.errors.append)
        bus.subscribe(EngineStateChanged, self.states.append)


def build(primary, proven, kind="stt"):
    bus = EventBus()
    seen = Recorder(bus)
    held = HoldFailures(bus)
    made = []

    def build_proven():
        made.append(1)
        return proven

    return FallbackEngine(kind, primary, held, build_proven, bus), seen, made


def test_a_failed_load_hands_over_with_one_plain_notice_and_no_failed_event():
    primary = Engine("qwen", load=RuntimeError("out of memory"))
    proven = Engine("whisper")
    eng, seen, _ = build(primary, proven)
    eng.load()
    eng.warm_up()
    assert eng.transcribe("a") == "whisper:a"
    assert primary.unloads >= 1 and primary.calls == ["load"]
    assert [e.code for e in seen.errors] == [NOTICE_CODES["stt"]]
    assert "standard voice model" in seen.errors[0].message
    assert "out of memory" in seen.errors[0].detail
    assert not [s for s in seen.states if s.state == "failed"]


def test_the_proven_engine_is_loaded_and_warmed_once():
    eng, _, _ = build(Engine("q", load=RuntimeError("x")), proven := Engine("w"))
    eng.load()
    eng.warm_up()
    assert proven.calls == ["load", "warm_up"]


def test_without_a_proven_model_the_load_failure_is_reported_as_before():
    eng, seen, _ = build(Engine("q", load=RuntimeError("no gpu")), None)
    with pytest.raises(RuntimeError, match="no gpu"):
        eng.load()
    failed = [s for s in seen.states if s.state == "failed"]
    assert len(failed) == 1 and failed[0].engine == "stt"
    assert not seen.errors


def test_a_failed_warm_up_hands_over():
    primary = Engine("q", warm=RuntimeError("compile stuck"))
    proven = Engine("w")
    eng, seen, _ = build(primary, proven)
    eng.load()
    eng.warm_up()
    assert eng.transcribe("a") == "w:a"
    assert len(seen.errors) == 1


def test_a_dead_server_mid_session_hands_over_and_retries_the_same_call():
    primary = Engine("q", call=urllib.error.URLError("connection refused"))
    proven = Engine("w")
    eng, seen, _ = build(primary, proven)
    eng.load()
    eng.warm_up()
    assert eng.transcribe("a") == "w:a"
    assert eng.transcribe("b") == "w:b"
    assert primary.calls.count("call") == 1
    assert len(seen.errors) == 1


def test_a_crashed_process_hands_over_whatever_the_error_looks_like():
    primary = Engine("q", call=KeyError("choices"), alive=False)
    eng, seen, _ = build(primary, Engine("w"), kind="mt")
    eng.load()
    assert eng.translate("a", None, []) == "w:a"
    assert "standard translation model" in seen.errors[0].message


def test_a_server_error_answer_counts_as_a_failure():
    err = urllib.error.HTTPError("u", 500, "oom", {}, None)
    eng, _, _ = build(Engine("q", call=err), Engine("w"))
    eng.load()
    assert eng.transcribe("a") == "w:a"


def test_one_bad_request_to_a_live_server_is_not_a_hand_over():
    err = urllib.error.HTTPError("u", 400, "bad", {}, None)
    eng, seen, made = build(Engine("q", call=err), Engine("w"))
    eng.load()
    with pytest.raises(urllib.error.HTTPError):
        eng.transcribe("a")
    assert not made and not seen.errors and not eng.degraded


def test_repeated_timeouts_from_a_live_server_are_a_hang():
    eng, _, made = build(Engine("q", call=TimeoutError("timed out")), Engine("w"))
    eng.load()
    for _ in range(MAX_CONSECUTIVE_TIMEOUTS - 1):
        with pytest.raises(TimeoutError):
            eng.transcribe("a")
        assert not made
    assert eng.transcribe("a") == "w:a"
    assert eng.degraded


def test_a_url_error_wrapping_a_timeout_counts_as_a_timeout():
    err = urllib.error.URLError(TimeoutError("timed out"))
    eng, _, made = build(Engine("q", call=err), Engine("w"))
    eng.load()
    with pytest.raises(urllib.error.URLError):
        eng.transcribe("a")
    assert not made


def test_a_success_resets_the_timeout_count():
    primary = Engine("q", call=TimeoutError("timed out"))
    eng, _, made = build(primary, Engine("w"))
    eng.load()
    for _ in range(MAX_CONSECUTIVE_TIMEOUTS - 1):
        with pytest.raises(TimeoutError):
            eng.transcribe("a")
    primary.call_error = None
    assert eng.transcribe("a") == "q:a"
    primary.call_error = TimeoutError("timed out")
    for _ in range(MAX_CONSECUTIVE_TIMEOUTS - 1):
        with pytest.raises(TimeoutError):
            eng.transcribe("a")
    assert not made


def test_a_dead_process_hands_over_on_the_first_timeout():
    eng, _, _ = build(
        Engine("q", call=TimeoutError("timed out"), alive=False), Engine("w")
    )
    eng.load()
    assert eng.transcribe("a") == "w:a"


def test_the_primary_is_told_to_fail_fast_only_when_a_backup_exists():
    for exists in (True, False):
        primary = Engine("q")
        bus = EventBus()
        eng = FallbackEngine(
            "stt", primary, HoldFailures(bus), lambda: None, bus,
            backup_exists=lambda: exists,
        )
        eng.load()
        assert primary.fail_fast is exists


def test_a_proven_engine_that_cannot_load_gives_up_once_and_does_not_loop():
    proven = Engine("w", load=RuntimeError("no model"))
    primary = Engine("q", call=urllib.error.URLError("gone"))
    eng, _, made = build(primary, proven)
    eng.load()
    with pytest.raises(RuntimeError, match="no model"):
        eng.transcribe("a")
    with pytest.raises(urllib.error.URLError):
        eng.transcribe("b")
    assert len(made) == 1


def test_an_error_from_the_proven_engine_is_not_swallowed():
    eng, _, _ = build(
        Engine("q", load=RuntimeError("x")), Engine("w", call=ValueError("bad"))
    )
    eng.load()
    with pytest.raises(ValueError):
        eng.transcribe("a")


def test_unload_stops_both_engines():
    primary, proven = Engine("q", load=RuntimeError("x")), Engine("w")
    eng, _, _ = build(primary, proven)
    eng.load()
    before = primary.unloads
    eng.unload()
    assert primary.unloads == before + 1 and proven.unloads == 1


def test_diagnostics_read_the_active_engine():
    proven = Engine("w")
    proven._device = "cuda"
    eng, _, _ = build(Engine("q", load=RuntimeError("x")), proven)
    eng.load()
    assert eng._device == "cuda"


def test_held_bus_forwards_everything_but_failed():
    bus = EventBus()
    seen = Recorder(bus)
    held = HoldFailures(bus)
    held.publish(EngineStateChanged("mt", "loading"))
    held.publish(EngineStateChanged("mt", "fallback_cpu", "oom"))
    held.publish(EngineStateChanged("mt", "failed", "boom"))
    assert [s.state for s in seen.states] == ["loading", "fallback_cpu"]
    assert held.last_failure == "boom"


class DeadProc:
    returncode = 1

    def poll(self):
        return 1

    def terminate(self):
        pass

    kill = terminate

    def wait(self, timeout=None):
        return 1


def test_a_real_llm_engine_whose_server_exits_falls_back(tmp_path):
    spec = MT_MODELS["hy-mt1.5-1.8b-q4"]
    gguf = tmp_path / "mt" / spec.id
    gguf.mkdir(parents=True)
    (gguf / spec.gguf_file).write_bytes(b"gguf")
    server = tmp_path / "llama-server.exe"
    server.write_bytes(b"")
    bus = EventBus()
    seen = Recorder(bus)
    held = HoldFailures(bus)
    primary = LlmTranslateEngine(
        spec, tmp_path,
        TranslateConfig(llm_server_path=str(server), device="cpu"),
        held, launcher=lambda cmd, log: DeadProc(),
    )
    proven = Engine("nllb")
    eng = FallbackEngine("mt", primary, held, lambda: proven, bus)
    eng.load()
    eng.warm_up()
    assert eng.translate("hi", None, []) == "nllb:hi"
    assert [e.code for e in seen.errors] == [NOTICE_CODES["mt"]]
    assert not [s for s in seen.states if s.state == "failed"]


def test_an_unreachable_server_fails_fast():
    import socket
    import time

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    started = time.monotonic()
    with pytest.raises(Exception) as info:
        llm_proc.post_json(f"http://127.0.0.1:{port}/x", {}, 10)
    assert time.monotonic() - started < 3
    assert llm_proc.is_server_failure(info.value)


def test_proven_models_come_from_what_is_downloaded(tmp_path):
    assert proven_stt_id(tmp_path) is None and proven_mt_id(tmp_path) is None
    (tmp_path / "whisper" / "tiny").mkdir(parents=True)
    (tmp_path / "whisper" / "tiny" / "model.bin").write_bytes(b"x")
    assert proven_stt_id(tmp_path) == "tiny"
    (tmp_path / "whisper" / "small").mkdir(parents=True)
    (tmp_path / "whisper" / "small" / "model.bin").write_bytes(b"x")
    assert proven_stt_id(tmp_path) == "small"
    folder = tmp_path / "mt" / "nllb-600M-int8"
    folder.mkdir(parents=True)
    (folder / "model.bin").write_bytes(b"x")
    assert proven_mt_id(tmp_path) is None
    (folder / "sentencepiece.bpe.model").write_bytes(b"x")
    assert proven_mt_id(tmp_path) == "nllb-600M-int8"


def test_guarded_factories_wrap_only_the_llama_engines(tmp_path):
    from vrcc.stt.registry import WHISPER_MODELS

    qwen = next(s for s in WHISPER_MODELS.values() if s.uses_llama_server)
    hy = MT_MODELS["hy-mt1.5-1.8b-q4"]
    wrapped = create_stt_engine(
        SttConfig(model=qwen.id), tmp_path / qwen.id, EventBus(),
        models_dir=tmp_path, guarded=True,
    )
    assert isinstance(wrapped, FallbackEngine)
    plain = create_stt_engine(
        SttConfig(model=qwen.id), tmp_path / qwen.id, EventBus(), models_dir=tmp_path
    )
    assert not isinstance(plain, FallbackEngine)
    assert isinstance(
        create_mt_engine(hy, tmp_path, TranslateConfig(), EventBus(), guarded=True),
        FallbackEngine,
    )
    nllb = MT_MODELS["nllb-600M-int8"]
    assert not isinstance(
        create_mt_engine(nllb, tmp_path, TranslateConfig(), EventBus(), guarded=True),
        FallbackEngine,
    )


def test_the_published_notice_text_matches_the_friendly_sentence():
    from vrcc.gui.icons import FRIENDLY_ERRORS

    for kind, code in NOTICE_CODES.items():
        eng, seen, _ = build(
            Engine("p", load=RuntimeError("x")), Engine("w"), kind=kind
        )
        eng.load()
        assert seen.errors[0].code == code
        assert seen.errors[0].message == FRIENDLY_ERRORS[code]
