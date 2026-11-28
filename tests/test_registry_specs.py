"""Tests for the STT/MT model registry data integrity (Whisper/MT specs)
and the ``lang_token`` mapping.
"""

from __future__ import annotations

import pytest

from vrcc.core.languages import get
from vrcc.stt.registry import WHISPER_MODELS, WhisperSpec
from vrcc.translate.registry import MT_MODELS, MtModelSpec, lang_token

KNOWN_FAMILIES = {"nllb", "m2m100", "madlad", "llm"}


# --------------------------------------------------------------------------
# Whisper registry integrity
# --------------------------------------------------------------------------

def test_whisper_key_equals_spec_id():
    for key, spec in WHISPER_MODELS.items():
        assert isinstance(spec, WhisperSpec)
        assert spec.id == key


def test_whisper_sizes_are_positive():
    for spec in WHISPER_MODELS.values():
        assert spec.size_mb > 0, f"{spec.id} has non-positive size"


def test_whisper_labels_non_empty():
    for spec in WHISPER_MODELS.values():
        assert spec.label


def test_whisper_english_only_is_bool():
    for spec in WHISPER_MODELS.values():
        assert isinstance(spec.english_only, bool)


def test_whisper_expected_models_present():
    expected = {
        "tiny",
        "base",
        "small",
        "medium",
        "large-v3",
        "large-v3-turbo",
        "distil-large-v3.5",
        "distil-small.en",
        "parakeet-tdt-0.6b-v3",
    }
    assert expected <= set(WHISPER_MODELS)


def test_whisper_distil_models_are_english_only():
    assert WHISPER_MODELS["distil-large-v3.5"].english_only is True
    assert WHISPER_MODELS["distil-small.en"].english_only is True


def test_whisper_multilingual_models_not_english_only():
    for mid in ("tiny", "base", "small", "medium", "large-v3"):
        assert WHISPER_MODELS[mid].english_only is False


def test_whisper_spec_is_frozen():
    spec = WHISPER_MODELS["small"]
    with pytest.raises(Exception):
        spec.size_mb = 1  # type: ignore[misc]


def test_backends_are_known():
    for spec in WHISPER_MODELS.values():
        assert spec.backend in {"whisper", "onnx_asr", "sensevoice", "qwen3_llama"}, (
            f"{spec.id}: {spec.backend!r}"
        )


def test_runs_on_onnxruntime_matches_backend():
    for spec in WHISPER_MODELS.values():
        assert spec.runs_on_onnxruntime == (spec.backend in {"onnx_asr", "sensevoice"})


def test_whisper_backed_specs_have_no_onnx_asr_fields():
    for spec in WHISPER_MODELS.values():
        if spec.backend == "whisper":
            assert spec.repo is None
            assert spec.quantization is None
            assert spec.asr_type is None
            assert spec.archive_url is None


def test_onnx_asr_backed_specs_are_fully_described():
    known_types = {"nemo-conformer-tdt"}
    for spec in WHISPER_MODELS.values():
        if spec.backend == "onnx_asr":
            assert spec.repo, f"{spec.id} missing repo"
            assert spec.asr_type in known_types, f"{spec.id}: {spec.asr_type!r}"


def test_english_only_specs_restrict_languages_to_english():
    for spec in WHISPER_MODELS.values():
        if spec.english_only:
            assert spec.languages == ("en",), f"{spec.id} greying needs languages"
            assert spec.auto_language is False


def _assert_european_25(languages):
    assert languages is not None
    assert len(languages) == 25
    # The subset of VRCC display languages the model must (not) cover.
    for code in ("en", "es", "fr", "de", "pt", "ru", "it", "pl", "nl", "uk"):
        assert code in languages
    for code in ("ja", "ko", "zh", "ar", "hi", "th", "vi", "tr"):
        assert code not in languages


def test_parakeet_spec_fields():
    spec = WHISPER_MODELS["parakeet-tdt-0.6b-v3"]
    assert spec.backend == "onnx_asr"
    assert spec.repo == "istupakov/parakeet-tdt-0.6b-v3-onnx"
    assert spec.quantization == "int8"
    assert spec.asr_type == "nemo-conformer-tdt"
    assert spec.english_only is False
    assert spec.auto_language is True  # detects the language within its set
    # ...but only the source == "auto" path still tags "en"; detect_language
    # (the heard stream) reports None, since it has no evidence either way.
    assert spec.reports_language is False
    _assert_european_25(spec.languages)


def test_sense_voice_spec_fields():
    spec = WHISPER_MODELS["sense-voice-small"]
    assert spec.backend == "sensevoice"
    assert spec.asr_type is None  # not an onnx-asr model type
    assert spec.quantization == "int8"
    assert spec.archive_url and spec.archive_url.endswith(".tar.bz2")
    assert spec.english_only is False
    # Detects the language AND reports which one, so a translating "auto"
    # source stays correct -- the one thing parakeet cannot do.
    assert spec.auto_language is True
    assert spec.reports_language is True
    assert spec.languages == ("en", "ja", "ko", "zh")


def test_language_restricted_specs_carry_a_note():
    """A restricted set the user cannot infer from the blurb is a trap; the
    english_only pair has its own wording, everything else must say so."""
    for spec in WHISPER_MODELS.values():
        if spec.languages is not None and not spec.english_only:
            assert spec.language_note, f"{spec.id} needs a language_note"


# --------------------------------------------------------------------------
# MT registry integrity
# --------------------------------------------------------------------------

def test_mt_key_equals_spec_id():
    for key, spec in MT_MODELS.items():
        assert isinstance(spec, MtModelSpec)
        assert spec.id == key


def test_mt_sizes_are_positive():
    for spec in MT_MODELS.values():
        assert spec.size_mb > 0, f"{spec.id} has non-positive size"


def test_mt_families_are_known():
    for spec in MT_MODELS.values():
        assert spec.family in KNOWN_FAMILIES, f"{spec.id} family {spec.family!r}"


def test_mt_licenses_non_empty():
    for spec in MT_MODELS.values():
        assert spec.license, f"{spec.id} missing license"


def test_mt_spm_file_and_repo_non_empty():
    for spec in MT_MODELS.values():
        if spec.family == "llm":
            assert spec.gguf_file, f"{spec.id} missing gguf_file"
        else:
            assert spec.spm_file, f"{spec.id} missing spm_file"
        assert spec.repo, f"{spec.id} missing repo"


def test_mt_prefix_side_valid():
    for spec in MT_MODELS.values():
        assert spec.prefix_side in {"source", "target"}


def test_mt_expected_models_present():
    expected = {
        "nllb-600M-int8",
        "nllb-1.3B-int8",
        "nllb-3.3B-int8",
        "m2m100-418M-int8",
        "m2m100-1.2B-int8",
        "madlad400-3b",
    }
    assert expected <= set(MT_MODELS)


def test_mt_spec_is_frozen():
    spec = MT_MODELS["nllb-600M-int8"]
    with pytest.raises(Exception):
        spec.repo = "x"  # type: ignore[misc]


# --------------------------------------------------------------------------
# lang_token
# --------------------------------------------------------------------------

def test_lang_token_nllb_is_verbatim():
    assert lang_token("nllb", get("Japanese")) == "jpn_Jpan"
    assert lang_token("nllb", get("English")) == "eng_Latn"


def test_lang_token_m2m100_wraps_code():
    assert lang_token("m2m100", get("Japanese")) == "__ja__"
    assert lang_token("m2m100", get("English")) == "__en__"


def test_lang_token_madlad_uses_angle_bracket():
    assert lang_token("madlad", get("Japanese")) == "<2ja>"
    assert lang_token("madlad", get("French")) == "<2fr>"


def test_lang_token_unknown_family_raises_value_error():
    with pytest.raises(ValueError):
        lang_token("bogus", get("English"))
