"""Static registry of the speech-to-text models VRCC offers.

Keys are exact model ids (``SttConfig.model`` holds one). The dict keeps its
historical ``WHISPER_MODELS`` name but covers four backends: faster-whisper
(``backend="whisper"``, ids are faster-whisper model ids), NeMo ONNX exports
run through onnx-asr (``"onnx_asr"``, downloaded from ``repo``, architecture
in ``asr_type``), models driven directly on onnxruntime because onnx-asr has
no class for them (``"sensevoice"``), and Qwen3-ASR GGUF files served by a
llama.cpp ``llama-server`` child (``"qwen3_llama"``).

``tier`` is a coarse speed/accuracy class. ``english_only`` marks distil models
that must not be offered for other source languages. ``languages`` (Whisper
codes) restricts a model to a subset (``None`` = unrestricted) and drives the
Settings greying. ``auto_language`` is False for models that cannot detect the
spoken language (they transcribe as English unless told otherwise).
``reports_language`` is False for models that detect it but cannot say which:
the main pipeline's "auto" source still tags every result "en" (a fallback the
translator depends on), while the heard stream's detect_language path reports
no language rather than guess.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Backends that run on onnxruntime rather than CTranslate2. They share two
# behaviours the GUI and the device resolution key off: greedy decoders (so the
# Speed/Quality beam has nothing to widen) and int8 graphs that are fast enough
# on the CPU to be worth leaving VRChat the VRAM.
ONNX_BACKENDS = ("onnx_asr", "sensevoice")


@dataclass(frozen=True)
class WhisperSpec:
    id: str
    label: str
    size_mb: int
    english_only: bool
    # Supported source languages as Whisper codes; None = unrestricted.
    languages: tuple[str, ...] | None = None
    # Plain-language name for that set, for the Models/Settings blurb. English
    # source text (this module stays i18n-free; vrcc.gui.model_labels marks it
    # for the catalog extractor and translates it).
    language_note: str | None = None
    # Whether the model detects the spoken language by itself ("auto" source).
    auto_language: bool = True
    # Whether it reports the language it detected, so the translator can be
    # told the right source. False = detects within its set but source ==
    # "auto" still tags "en"; detect_language (the heard stream) reports
    # None instead of guessing.
    reports_language: bool = True
    backend: str = "whisper"       # "whisper" | "onnx_asr" | "sensevoice"
    repo: str | None = None        # HF repo for the onnx_asr backend
    quantization: str | None = None  # quantization file suffix ("int8")
    asr_type: str | None = None    # onnx-asr model type ("nemo-conformer-*")
    # Archive to fetch and unpack instead of an HF snapshot, for models
    # published only as a release tarball. Members land flat in the model dir.
    archive_url: str | None = None
    # llama.cpp backend: the Hugging Face commit the files are pinned to and
    # each file with its exact byte size, which is also the completeness check.
    revision: str | None = None
    files: tuple[tuple[str, int], ...] = ()
    license: str = ""
    # Selectable but never recommended, ranked or offered by the wizard.
    experimental: bool = False

    @property
    def runs_on_onnxruntime(self) -> bool:
        return self.backend in ONNX_BACKENDS

    @property
    def uses_llama_server(self) -> bool:
        return self.backend == "qwen3_llama"

    def missing_files(self, model_dir: Path) -> list[str]:
        """Pinned files absent from ``model_dir`` or not the pinned size, which
        is how a truncated download shows."""
        missing = []
        for name, size in self.files:
            try:
                whole = (model_dir / name).stat().st_size == size
            except OSError:
                whole = False
            if not whole:
                missing.append(name)
        return missing

    @property
    def fixed_decoding(self) -> bool:
        """Greedy decoder: the Speed / Quality beam has nothing to widen."""
        return self.backend != "whisper"


# The 25 European languages Parakeet TDT 0.6B v3 supports (Whisper codes).
_EUROPEAN_25_LANGUAGES = (
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu",
    "it", "lv", "lt", "mt", "pl", "pt", "ro", "ru", "sk", "sl", "es", "sv",
    "uk",
)

# SenseVoice-Small's languages as Whisper codes. It also transcribes Cantonese,
# which has no VRCC display language of its own. Note "zh" here means Simplified
# script: the model has no Traditional mode and no initial_prompt lever like the
# faster-whisper path uses, so a Traditional source gets Simplified glyphs.
_SENSEVOICE_LANGUAGES = ("en", "ja", "ko", "zh")


# Qwen3-ASR's card lists 30 languages. Only these four were measured, so only
# these are offered (benchmarks/QWEN3_ASR.md on branch stt-qwen3-asr-bench).
_QWEN3_LANGUAGES = ("en", "ja", "ko", "zh")

# Commits and file sizes read from the ggml-org model pages on 2026-11-08.
_QWEN3_1_7B_REVISION = "36a678687ba7d07a74ca70ccb0e36902e005fb80"
_QWEN3_0_6B_REVISION = "928ab958557df9aa2ef1c93e0e83c7ad0933fae2"


WHISPER_MODELS: dict[str, WhisperSpec] = {
    spec.id: spec
    for spec in (
        WhisperSpec("tiny", "Tiny", 75, False),
        WhisperSpec("base", "Base", 145, False),
        WhisperSpec("small", "Small", 484, False),
        WhisperSpec("medium", "Medium", 1530, False),
        WhisperSpec("large-v3", "Large v3", 3090, False),
        WhisperSpec("large-v3-turbo", "Large v3 Turbo", 1620, False),
        WhisperSpec(
            "distil-large-v3.5", "Distil-Large v3.5 (English)", 1510,
            True, languages=("en",), auto_language=False,
        ),
        WhisperSpec(
            "distil-small.en", "Distil-Small (English)", 332,
            True, languages=("en",), auto_language=False,
        ),
        WhisperSpec(
            "parakeet-tdt-0.6b-v3", "Parakeet v3 (European languages)", 690,
            False,
            languages=_EUROPEAN_25_LANGUAGES,
            language_note="European languages only",
            # Detects within its set; source == "auto" still tags "en", but
            # detect_language (the heard stream) reports None instead of
            # guessing.
            reports_language=False,
            backend="onnx_asr",
            repo="istupakov/parakeet-tdt-0.6b-v3-onnx",
            quantization="int8",
            asr_type="nemo-conformer-tdt",
        ),
        WhisperSpec(
            "sense-voice-small", "SenseVoice (Chinese/Japanese/Korean/English)",
            240, False,
            languages=_SENSEVOICE_LANGUAGES,
            language_note="Chinese, Japanese, Korean and English only",
            backend="sensevoice",
            repo="FunAudioLLM/SenseVoiceSmall",
            quantization="int8",
            # Published only as a sherpa-onnx release tarball; the upstream HF
            # repo above is the origin the export names, not a fetchable
            # onnxruntime layout.
            archive_url=(
                "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
                "/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2"
            ),
        ),
        WhisperSpec(
            "qwen3-asr-1.7b-q8", "Qwen3-ASR 1.7B (experimental, Apache-2.0)", 2521, False,
            languages=_QWEN3_LANGUAGES,
            language_note="Chinese, Japanese, Korean and English only",
            backend="qwen3_llama",
            repo="ggml-org/Qwen3-ASR-1.7B-GGUF",
            revision=_QWEN3_1_7B_REVISION,
            files=(
                ("Qwen3-ASR-1.7B-Q8_0.gguf", 2165034944),
                ("mmproj-Qwen3-ASR-1.7B-Q8_0.gguf", 355709344),
            ),
            license="Apache-2.0",
            experimental=True,
        ),
        WhisperSpec(
            "qwen3-asr-0.6b-q8", "Qwen3-ASR 0.6B (experimental, Apache-2.0)", 1019, False,
            languages=_QWEN3_LANGUAGES,
            language_note="Chinese, Japanese, Korean and English only",
            backend="qwen3_llama",
            repo="ggml-org/Qwen3-ASR-0.6B-GGUF",
            revision=_QWEN3_0_6B_REVISION,
            files=(
                ("Qwen3-ASR-0.6B-Q8_0.gguf", 804749248),
                ("mmproj-Qwen3-ASR-0.6B-Q8_0.gguf", 214392480),
            ),
            license="Apache-2.0",
            experimental=True,
        ),
    )
}
