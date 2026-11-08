"""Request and reply shapes for Qwen3-ASR behind llama-server's ``/completion``.

Pure functions, no I/O and no Qt. The model is a chat model: the audio sits in
a user turn and the assistant turn starts with ``language <Name><asr_text>``
followed by the transcript. Leaving that header to the model is auto language
detection (``language None`` means it heard no speech); appending it forces the
language.
"""

from __future__ import annotations

import base64
import io
import re
import wave
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000

_PREFIX = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>"
_SUFFIX = "<|audio_end|><|im_end|>\n<|im_start|>assistant\n"
_ASR_TEXT = "<asr_text>"
_SPECIAL = re.compile(r"<\|[a-z_]+\|>")

# Name the model uses -> Whisper-style code the rest of the app uses. Cantonese
# has no display language of its own; its script is Chinese either way.
NAME_TO_CODE = {
    "Chinese": "zh", "English": "en", "Cantonese": "zh", "Arabic": "ar",
    "German": "de", "French": "fr", "Spanish": "es", "Portuguese": "pt",
    "Indonesian": "id", "Italian": "it", "Korean": "ko", "Russian": "ru",
    "Thai": "th", "Vietnamese": "vi", "Japanese": "ja", "Turkish": "tr",
    "Hindi": "hi", "Malay": "ms", "Dutch": "nl", "Swedish": "sv",
    "Danish": "da", "Finnish": "fi", "Polish": "pl", "Czech": "cs",
    "Filipino": "tl", "Persian": "fa", "Greek": "el", "Hungarian": "hu",
    "Macedonian": "mk", "Romanian": "ro",
}
CODE_TO_NAME = {
    "zh": "Chinese", "en": "English", "ar": "Arabic", "de": "German",
    "fr": "French", "es": "Spanish", "pt": "Portuguese", "id": "Indonesian",
    "it": "Italian", "ko": "Korean", "ru": "Russian", "th": "Thai",
    "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish", "hi": "Hindi",
    "ms": "Malay", "nl": "Dutch", "sv": "Swedish", "da": "Danish",
    "fi": "Finnish", "pl": "Polish", "cs": "Czech", "tl": "Filipino",
    "fa": "Persian", "el": "Greek", "hu": "Hungarian", "mk": "Macedonian",
    "ro": "Romanian",
}


@dataclass(frozen=True)
class Reply:
    """One decode. ``language`` is the name from the header (``None`` when the
    model said it heard no speech) and ``mean_logprob`` averages the transcript
    tokens only, ``None`` when the server sent no probabilities."""

    text: str
    language: str | None
    mean_logprob: float | None
    truncated: bool


def build_prompt(marker: str, language: str | None) -> str:
    prompt = _PREFIX + marker + _SUFFIX
    if language:
        prompt += f"language {language}{_ASR_TEXT}"
    return prompt


def max_new_tokens(seconds: float) -> int:
    return int(20 * seconds) + 32


def wav_b64(samples: np.ndarray) -> str:
    pcm = (np.clip(np.asarray(samples, np.float32), -1.0, 1.0) * 32767.0)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm.astype("<i2").tobytes())
    return base64.b64encode(buf.getvalue()).decode()


def request_body(
    marker: str, samples: np.ndarray, language: str | None
) -> dict:
    return {
        "prompt": {
            "prompt_string": build_prompt(marker, language),
            "multimodal_data": [wav_b64(samples)],
        },
        "temperature": 0,
        "cache_prompt": False,
        "n_predict": max_new_tokens(len(samples) / SAMPLE_RATE),
        "n_probs": 1,
    }


def _mean_transcript_logprob(probs: list | None) -> float | None:
    """Mean logprob of the tokens after ``<asr_text>`` (all of them when the
    marker was part of the prompt rather than of the reply)."""
    if not probs:
        return None
    start = next(
        (i + 1 for i, entry in enumerate(probs) if entry.get("token") == _ASR_TEXT),
        0,
    )
    values = [float(e["logprob"]) for e in probs[start:] if "logprob" in e]
    return sum(values) / len(values) if values else None


def parse_reply(reply: dict, forced: str | None) -> Reply:
    """Split a ``/completion`` reply into text and the language it was in."""
    cleaned = _SPECIAL.sub("", reply.get("content") or "")
    head, sep, body = cleaned.partition(_ASR_TEXT)
    if not sep:
        head, body = ("", cleaned) if forced else (cleaned, "")
    match = re.match(r"\s*language\s+(\S+)", head)
    name = forced if forced else (match.group(1) if match else None)
    if name == "None":
        name = None
    return Reply(
        text=body.strip(),
        language=name,
        mean_logprob=_mean_transcript_logprob(reply.get("completion_probabilities")),
        truncated=reply.get("stop_type") == "limit",
    )
