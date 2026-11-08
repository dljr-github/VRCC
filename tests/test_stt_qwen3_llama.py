"""Qwen3LlamaEngine decisions against a stand-in llama-server: request shape,
language handling and what counts as no speech."""

from __future__ import annotations

import base64
import io
import logging
import wave

import numpy as np
import pytest

from tests.qwen3_fakes import (
    MARKER, REAL, SPEECH, auto_then_forced, make, models, prompt_of, reply,
)
from vrcc.core.bus import EventBus
from vrcc.core.config import SttConfig
from vrcc.stt import create_stt_engine
from vrcc.stt.qwen3_llama import Qwen3LlamaEngine


def test_request_names_the_media_marker_and_carries_the_audio(models):
    h = make(models, lambda b: reply("language Japanese<asr_text>こんにちは"))
    try:
        h.engine.transcribe(SPEECH)
        (req,) = h.fake.requests
        assert MARKER in prompt_of(req)
        (blob,) = req["prompt"]["multimodal_data"]
        with wave.open(io.BytesIO(base64.b64decode(blob))) as wav:
            assert wav.getframerate() == 16000 and wav.getnframes() == 16000
        assert req["temperature"] == 0 and req["n_probs"] == 1
    finally:
        h.engine.unload()


def test_auto_source_reports_the_detected_language(models):
    h = make(models, lambda b: reply("language Korean<asr_text>안녕하세요"))
    try:
        result = h.engine.transcribe(SPEECH)
        assert (result.text, result.language) == ("안녕하세요", "ko")
        assert len(h.fake.requests) == 1
    finally:
        h.engine.unload()


def test_a_pinned_language_that_matches_costs_no_second_decode(models):
    h = make(models, lambda b: reply("language Japanese<asr_text>はい"),
             source_language="Japanese")
    try:
        assert h.engine.transcribe(SPEECH).language == "ja"
        assert len(h.fake.requests) == 1
    finally:
        h.engine.unload()


def test_a_pinned_language_that_differs_is_decoded_again_forced(models):
    respond = auto_then_forced(
        reply("language English<asr_text>Oh"),
        reply("はい", header=False),
    )
    h = make(models, respond, source_language="Japanese")
    try:
        result = h.engine.transcribe(SPEECH)
        assert (result.text, result.language) == ("はい", "ja")
        assert len(h.fake.requests) == 2
        assert prompt_of(h.fake.requests[1]).endswith("language Japanese<asr_text>")
    finally:
        h.engine.unload()


def test_chinese_traditional_is_forced_as_chinese(models):
    respond = auto_then_forced(
        reply("language Japanese<asr_text>x"), reply("你好", header=False)
    )
    h = make(models, respond, source_language="Chinese Traditional")
    try:
        assert h.engine.transcribe(SPEECH).language == "zh"
        assert prompt_of(h.fake.requests[1]).endswith("language Chinese<asr_text>")
    finally:
        h.engine.unload()


def test_detect_language_ignores_the_pin(models):
    h = make(models, lambda b: reply("language English<asr_text>hello"),
             source_language="Japanese")
    try:
        result = h.engine.transcribe(SPEECH, detect_language=True)
        assert result.language == "en" and len(h.fake.requests) == 1
    finally:
        h.engine.unload()


def test_a_language_outside_the_model_set_is_not_forced(models):
    h = make(models, lambda b: reply("language Spanish<asr_text>hola"),
             source_language="Spanish")
    try:
        assert h.engine.transcribe(SPEECH).language == "es"
        assert len(h.fake.requests) == 1
    finally:
        h.engine.unload()


def test_the_pin_is_read_per_call(models):
    respond = auto_then_forced(
        reply("language English<asr_text>hi"), reply("はい", header=False)
    )
    h = make(models, respond, source_language="English")
    try:
        assert h.engine.transcribe(SPEECH).text == "hi"
        h.engine._cfg.source_language = "Japanese"
        assert h.engine.transcribe(SPEECH).text == "はい"
    finally:
        h.engine.unload()


@pytest.mark.parametrize("pinned", ["auto", "Japanese"])
def test_no_speech_is_dropped_even_when_a_language_is_pinned(models, pinned, caplog):
    h = make(models, lambda b: reply("language None<asr_text>", header=False),
             source_language=pinned)
    try:
        with caplog.at_level(logging.DEBUG, logger="vrcc.stt.qwen3_llama"):
            assert h.engine.transcribe(SPEECH) is None
        assert "verdict=no_speech" in caplog.text
        assert len(h.fake.requests) == 1
    finally:
        h.engine.unload()


def test_an_unlikely_transcript_is_gated_on_its_mean_logprob(models, caplog):
    h = make(models, lambda b: reply("language Chinese<asr_text>在大时代中", lp=-1.5))
    try:
        with caplog.at_level(logging.DEBUG, logger="vrcc.stt.qwen3_llama"):
            assert h.engine.transcribe(SPEECH) is None
        assert "verdict=gated_avg_logprob" in caplog.text
    finally:
        h.engine.unload()


def test_a_confident_transcript_passes_the_gate_and_reports_its_logprob(models):
    h = make(models, lambda b: reply("language English<asr_text>fine", lp=-0.3))
    try:
        assert h.engine.transcribe(SPEECH).avg_logprob == pytest.approx(-0.3)
    finally:
        h.engine.unload()


def test_a_runaway_decode_is_dropped(models, caplog):
    h = make(models, lambda b: reply("language English<asr_text>a a a a", stop="limit"))
    try:
        with caplog.at_level(logging.DEBUG, logger="vrcc.stt.qwen3_llama"):
            assert h.engine.transcribe(SPEECH) is None
        assert "verdict=runaway" in caplog.text
    finally:
        h.engine.unload()


def test_an_empty_forced_decode_is_dropped(models):
    respond = auto_then_forced(
        reply("language English<asr_text>Oh"), reply("", header=False)
    )
    h = make(models, respond, source_language="Japanese")
    try:
        assert h.engine.transcribe(SPEECH) is None
    finally:
        h.engine.unload()


def test_an_unrecognised_language_name_is_dropped_on_auto(models):
    h = make(models, lambda b: reply("language Klingon<asr_text>qapla"))
    try:
        assert h.engine.transcribe(SPEECH) is None
    finally:
        h.engine.unload()


@pytest.mark.parametrize(
    "audio, verdict",
    [
        (np.zeros(16000, dtype=np.float32), "silent"),
        (np.full(16000, 5e-4, dtype=np.float32), "silent"),
        (np.full(800, 0.1, dtype=np.float32), "too_short"),
    ],
)
def test_audio_that_cannot_hold_speech_never_reaches_the_server(
    models, audio, verdict, caplog
):
    h = make(models, lambda b: reply("language English<asr_text>x"))
    try:
        with caplog.at_level(logging.DEBUG, logger="vrcc.stt.qwen3_llama"):
            assert h.engine.transcribe(audio) is None
        assert f"verdict={verdict}" in caplog.text
        assert h.fake.requests == []
    finally:
        h.engine.unload()




# -- factory -------------------------------------------------------------------


def test_factory_builds_the_engine_with_the_given_models_dir(tmp_path):
    folder = tmp_path / "whisper" / REAL.id
    engine = create_stt_engine(
        SttConfig(model=REAL.id), folder, EventBus(),
        models_dir=tmp_path, server_path="x",
    )
    assert isinstance(engine, Qwen3LlamaEngine)
    assert engine._models_dir == tmp_path and engine._server_path == "x"


def test_factory_honours_an_explicit_model_id(tmp_path):
    engine = create_stt_engine(
        SttConfig(model="small"), tmp_path / "whisper" / REAL.id, EventBus(),
        model_id=REAL.id, models_dir=tmp_path,
    )
    assert isinstance(engine, Qwen3LlamaEngine)
