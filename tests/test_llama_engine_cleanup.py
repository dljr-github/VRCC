"""Both llama-server engines against stand-in servers: cleanup after a failed
warm-up, the end-of-run engine label and what a pinned-language redecode
reports."""

from __future__ import annotations

import logging

import pytest

from tests.qwen3_fakes import (
    SPEECH, auto_then_forced, make as make_stt, models, reply,
)
from tests.test_llm_engine import FakeServer as MtFakeServer
from tests.test_llm_engine import make as make_mt
from tests.test_llm_engine import models as mt_models
from vrcc.core.pipeline_stats import _engine_label
from vrcc.translate import llm_engine


def test_a_failed_stt_warm_up_stops_the_server(models):
    h = make_stt(models, lambda body: {"content": 5})
    proc = h.engine._proc
    try:
        with pytest.raises(TypeError):
            h.engine.warm_up()
        assert len(h.fake.requests) == 1
        assert proc.alive is False
        assert h.engine._proc is None and h.engine._base_url is None
    finally:
        h.engine.unload()


def test_a_failed_mt_warm_up_stops_the_server(mt_models):
    def drop(prompt):
        raise RuntimeError("server fell over")

    fake = MtFakeServer(reply=drop)
    eng = make_mt(mt_models, fake)
    eng.load()
    proc = eng._proc
    try:
        with pytest.raises(OSError):
            eng.warm_up()
        assert len(fake.requests) == 1
        assert proc.alive is False
        assert eng._proc is None and eng._pool is None and eng._base_url is None
    finally:
        eng.unload()


def test_an_empty_mt_warm_up_stops_the_server(mt_models, monkeypatch):
    fake = MtFakeServer()
    eng = make_mt(mt_models, fake)
    eng.load()
    proc = eng._proc
    monkeypatch.setattr(llm_engine, "supports", lambda _lang: False)
    try:
        with pytest.raises(RuntimeError, match="no output"):
            eng.warm_up()
        assert fake.requests == []
        assert proc.alive is False
        assert eng._proc is None and eng._pool is None and eng._base_url is None
    finally:
        eng.unload()


def test_the_stt_label_names_the_llama_cpp_device_until_unload(models):
    h = make_stt(models, lambda body: reply("language None<asr_text>", header=False))
    try:
        h.engine.warm_up()
        assert _engine_label(h.engine).startswith("llama.cpp cpu")
    finally:
        h.engine.unload()
    assert _engine_label(h.engine) == "-:-"


def test_the_mt_label_names_the_llama_cpp_device_until_unload(mt_models):
    eng = make_mt(mt_models, MtFakeServer())
    eng.load()
    try:
        eng.warm_up()
        assert _engine_label(eng).startswith("llama.cpp cpu")
    finally:
        eng.unload()
    assert _engine_label(eng) == "-:-"


def test_a_forced_decode_reports_its_own_logprob(models, caplog):
    respond = auto_then_forced(
        reply("language English<asr_text>Oh", lp=-0.05),
        reply("はい", lp=-0.30, header=False),
    )
    h = make_stt(models, respond, source_language="Japanese")
    try:
        with caplog.at_level(logging.DEBUG, logger="vrcc.stt.qwen3_llama"):
            result = h.engine.transcribe(SPEECH)
        assert (result.text, result.language) == ("はい", "ja")
        assert result.avg_logprob == pytest.approx(-0.30)
        assert "avg_logprob=-0.300" in caplog.text
    finally:
        h.engine.unload()


def test_a_forced_decode_without_probabilities_keeps_the_auto_logprob(models):
    respond = auto_then_forced(
        reply("language English<asr_text>Oh", lp=-0.05),
        {"content": "はい", "stop_type": "eos"},
    )
    h = make_stt(models, respond, source_language="Japanese")
    try:
        assert h.engine.transcribe(SPEECH).avg_logprob == pytest.approx(-0.05)
    finally:
        h.engine.unload()


@pytest.mark.parametrize(
    "forced, verdict",
    [
        (reply("は は は は", header=False, stop="limit"), "runaway"),
        (reply("", header=False), "empty"),
    ],
)
def test_a_dropped_forced_decode_is_logged_with_its_own_verdict(
    models, caplog, forced, verdict
):
    respond = auto_then_forced(reply("language English<asr_text>Oh"), forced)
    h = make_stt(models, respond, source_language="Japanese")
    try:
        with caplog.at_level(logging.DEBUG, logger="vrcc.stt.qwen3_llama"):
            assert h.engine.transcribe(SPEECH) is None
        assert f"verdict={verdict}" in caplog.text
        assert len(h.fake.requests) == 2
    finally:
        h.engine.unload()
