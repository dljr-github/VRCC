"""Request and reply shapes for Qwen3-ASR behind llama-server (no server)."""

from __future__ import annotations

import base64
import io
import wave

import numpy as np
import pytest

from vrcc.stt import qwen3_protocol as proto

MARKER = "<__media_abc__>"


def test_auto_prompt_ends_at_the_assistant_turn():
    prompt = proto.build_prompt(MARKER, None)
    assert prompt.startswith("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>")
    assert MARKER in prompt
    assert prompt.endswith("<|audio_end|><|im_end|>\n<|im_start|>assistant\n")


def test_forced_prompt_appends_the_language_header():
    prompt = proto.build_prompt(MARKER, "Japanese")
    assert prompt.endswith("<|im_start|>assistant\nlanguage Japanese<asr_text>")


def test_request_carries_the_audio_as_a_wav_and_asks_for_logprobs():
    samples = np.linspace(-0.5, 0.5, 8000, dtype=np.float32)
    body = proto.request_body(MARKER, samples, None)
    assert MARKER in body["prompt"]["prompt_string"]
    (blob,) = body["prompt"]["multimodal_data"]
    with wave.open(io.BytesIO(base64.b64decode(blob))) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
        assert wav.getnframes() == 8000
    assert body["temperature"] == 0 and body["cache_prompt"] is False
    assert body["n_probs"] == 1
    assert body["n_predict"] == proto.max_new_tokens(0.5)


def test_wav_clips_out_of_range_samples():
    blob = proto.wav_b64(np.array([2.0, -2.0], dtype=np.float32))
    with wave.open(io.BytesIO(base64.b64decode(blob))) as wav:
        frames = np.frombuffer(wav.readframes(2), dtype="<i2")
    assert frames.tolist() == [32767, -32767]


def _reply(content, probs=None, stop="eos"):
    return {"content": content, "completion_probabilities": probs, "stop_type": stop}


def test_auto_reply_splits_header_from_text():
    probs = [
        {"token": "language", "logprob": -0.001},
        {"token": " Japanese", "logprob": -0.002},
        {"token": "<asr_text>", "logprob": 0.0},
        {"token": "こんにちは", "logprob": -0.2},
        {"token": "。", "logprob": -0.4},
    ]
    out = proto.parse_reply(_reply("language Japanese<asr_text>こんにちは。", probs), None)
    assert (out.text, out.language) == ("こんにちは。", "Japanese")
    assert out.mean_logprob == pytest.approx(-0.3)
    assert not out.truncated


def test_no_speech_reply_has_no_language_and_no_text():
    out = proto.parse_reply(_reply("language None<asr_text>"), None)
    assert (out.text, out.language) == ("", None)


def test_reply_without_the_marker_is_not_taken_for_a_transcript():
    out = proto.parse_reply(_reply("language Japanese"), None)
    assert out.text == "" and out.language == "Japanese"


def test_forced_reply_is_all_transcript():
    probs = [{"token": "hi", "logprob": -0.1}, {"token": "!", "logprob": -0.3}]
    out = proto.parse_reply(_reply("hi!", probs), "English")
    assert (out.text, out.language) == ("hi!", "English")
    assert out.mean_logprob == pytest.approx(-0.2)


def test_special_tokens_are_stripped():
    out = proto.parse_reply(_reply("language English<asr_text>hello<|im_end|>"), None)
    assert out.text == "hello"


def test_a_length_stop_marks_the_reply_truncated():
    assert proto.parse_reply(_reply("language English<asr_text>a", stop="limit"), None).truncated


def test_missing_probabilities_leave_the_mean_unset():
    assert proto.parse_reply(_reply("language English<asr_text>a"), None).mean_logprob is None


def test_code_and_name_tables_agree_for_the_measured_languages():
    for code in ("en", "ja", "ko", "zh"):
        assert proto.NAME_TO_CODE[proto.CODE_TO_NAME[code]] == code
    assert proto.CODE_TO_NAME["zh"] == "Chinese"
    assert proto.NAME_TO_CODE["Cantonese"] == "zh"
