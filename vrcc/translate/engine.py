"""CTranslate2 translation engine: model load, batched translate, CPU fallback.

Wraps one ``Translator`` + :class:`MtTokenizer`, translating a phrase to all N
targets in a SINGLE ``translate_batch`` (layout keyed off ``spec.prefix_side``,
noted inline). Lazy ``ctranslate2``; an unusable CUDA (out of VRAM, or missing
its runtime libraries) -> CPU int8 once. Zero Qt.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from vrcc.core.bus import EventBus
from vrcc.core.config import TranslateConfig
from vrcc.core.events import EngineStateChanged
from vrcc.core.hardware import resolve
from vrcc.core.languages import Language, get
from vrcc.translate.punctuation import normalize
from vrcc.translate.registry import MtModelSpec, distinct_targets
from vrcc.translate.tokenizers import MtTokenizer

logger = logging.getLogger("vrcc.translate.engine")

# NLLB opens one-to-three word fragments with "- " as if they were dialogue
# lines (11% of fragments on the 600M model, tools/bench_mt.py).
_LEADING_DASH = re.compile(r"^-\s+")

# Case-insensitive substrings marking CUDA as unusable (one-shot CPU fallback):
# out of VRAM, or missing runtime libraries. The last entry is the ctranslate2
# dynamic-loader message ("Library cublas64_12.dll is not found or cannot be
# loaded", same phrasing on Windows and Linux), raised at model build or the
# first CUDA op when a CPU-only install drives a visible GPU.
_CUDA_FALLBACK_MARKERS = (
    "out of memory",
    "cublas_status_alloc_failed",
    "is not found or cannot be loaded",
)

# The device/compute the engine falls back to when CUDA is unusable.
_CPU_FALLBACK = ("cpu", 0, "int8")


def _is_cuda_unusable(exc: Exception) -> bool:
    """True if ``exc`` reads like CUDA being unusable: out of VRAM, or a
    runtime library CTranslate2 needs is missing."""
    text = str(exc).lower()
    return any(marker in text for marker in _CUDA_FALLBACK_MARKERS)


def maybe_language(display: str):
    """The Language behind a display name, or None for one the registry does
    not know (a hand-edited config must not break the warm-up)."""
    try:
        return get(display)
    except KeyError:
        return None


class TranslateEngine:
    """One loaded CTranslate2 MT model plus its tokenizer and layout rules.

    Single-caller contract: driven by exactly one worker thread. ``translate()``
    and ``unload()`` aren't thread-safe against each other (unload drops the
    translator mid-flight); serialize all calls on one thread.
    """

    def __init__(
        self,
        spec: MtModelSpec,
        model_dir: Path,
        cfg: TranslateConfig,
        bus: EventBus,
        translator_factory=None,
        strip_dash: bool = True,
    ) -> None:
        self._spec = spec
        self._model_dir = Path(model_dir)
        self._cfg = cfg
        self._bus = bus
        # Defaults to ``ctranslate2.Translator``, resolved lazily in load() so
        # the native import stays out of module import time. Tests inject fakes.
        self._translator_factory = translator_factory
        # tools/bench_mt.py turns this off: its dash columns count what the
        # decoder emits, which the strip would hide.
        self._strip_dash = strip_dash

        self._translator = None
        self._tokenizer: MtTokenizer | None = None
        self._device: str | None = None
        self._compute_type: str | None = None

    # -- lifecycle ---------------------------------------------------------

    def load(self) -> None:
        """Build the ``Translator`` + ``MtTokenizer`` and announce readiness.

        Publishes ``loading`` then ``ready`` (``detail="<device>:<compute>"``).
        An unusable CUDA (VRAM OOM, or a missing runtime library) while
        building the GPU translator triggers one ``fallback_cpu`` + rebuild on
        ``("cpu", 0, "int8")``; any other error publishes ``failed`` and
        re-raises.
        """
        self._bus.publish(EngineStateChanged("mt", "loading"))
        try:
            device, index, compute = resolve(
                self._cfg.device, self._cfg.device_index, self._cfg.compute_type
            )
            try:
                self._translator = self._build_translator(device, index, compute)
            except RuntimeError as exc:
                if not _is_cuda_unusable(exc):
                    raise
                self._fallback_to_cpu(str(exc))

            self._tokenizer = MtTokenizer(
                self._model_dir / self._spec.spm_file, self._spec.family
            )
            self._bus.publish(
                EngineStateChanged(
                    "mt", "ready", f"{self._device}:{self._compute_type}"
                )
            )
        except Exception as exc:
            self._translator = None
            self._tokenizer = None
            self._bus.publish(EngineStateChanged("mt", "failed", str(exc)))
            raise

    def warm_up(self) -> None:
        """Run one throwaway translation to prime kernels/allocations (result
        discarded). Errors are not swallowed -- a failed warm-up means the
        engine is unhealthy, which is the whole point of doing it.

        The target has to differ from the source: :meth:`translate` drops a
        target that resolves onto it, so warming "hello" from English into a
        first target of English decoded nothing at all and reported a healthy
        engine without having touched the decoder.
        """
        source = get("English")
        target = next(
            (
                lang
                for lang in (maybe_language(name) for name in self._cfg.targets)
                if lang is not None and lang != source
            ),
            get("Japanese"),
        )
        if not self.translate("hello", source, [target]):
            raise RuntimeError(
                "MT warm-up produced no output; the engine cannot be verified"
            )

    def unload(self) -> None:
        """Drop the translator and tokenizer. Safe to call when not loaded."""
        self._translator = None
        self._tokenizer = None

    # -- translation -------------------------------------------------------

    def translate(
        self, text: str, src: Language, targets: list[Language]
    ) -> list[tuple[str, str]]:
        """Translate ``text`` from ``src`` into every distinct target in one batch.

        Returns ``[(target.display, translated_text), ...]`` in target order via
        a single ``translate_batch`` (layout per model family, below). The list
        can be SHORTER than ``targets``: a family with one control token for two
        of them (m2m100 and madlad share one for both Chinese scripts) would
        otherwise run the same decode twice and return the same text twice.
        Each decoded hypothesis passes through
        :func:`vrcc.translate.punctuation.normalize`, keyed on that entry's own
        target rather than on the batch: the checkpoints write CJK with ASCII
        marks, and only the target names the script to repair them into.
        Raises ``RuntimeError`` if called before :meth:`load`.
        """
        if self._translator is None or self._tokenizer is None:
            raise RuntimeError(
                "TranslateEngine.translate() called before a successful load(); "
                "call load() first."
            )

        targets = distinct_targets(self._spec.family, list(targets), src)

        tok = self._tokenizer
        if self._spec.prefix_side == "source":
            # madlad: target rides on the source side -> one encoding per target.
            source = [tok.encode_source(text, src, tgt=t) for t in targets]
            target_prefix = None
        else:
            # nllb / m2m100: identical source, per-entry decoder prefix.
            source_tokens = tok.encode_source(text, src)
            source = [source_tokens for _ in targets]
            target_prefix = [tok.target_prefix(t) for t in targets]

        kwargs = {"beam_size": self._cfg.beam_size, "return_scores": False}
        # Anti-loop guards; penalty 1.0 (the default) or size 0 disables one.
        if self._cfg.repetition_penalty != 1.0:
            kwargs["repetition_penalty"] = self._cfg.repetition_penalty
        if self._cfg.no_repeat_ngram_size > 0:
            kwargs["no_repeat_ngram_size"] = self._cfg.no_repeat_ngram_size
        kwargs.update(self._cfg.extra_translate_kwargs)  # user wins, last word

        results = self._run_batch(source, target_prefix, kwargs)
        keep_dash = not self._strip_dash or text.lstrip().startswith("-")
        out = []
        for t, r in zip(targets, results):
            decoded = tok.decode(list(r.hypotheses[0]))
            if not keep_dash:
                decoded = _LEADING_DASH.sub("", decoded)
            out.append((t.display, normalize(decoded, t)))
        return out

    # -- internals ---------------------------------------------------------

    def _translator_ctor(self):
        """The translator factory, importing ``ctranslate2`` lazily if needed."""
        factory = self._translator_factory
        if factory is None:
            import ctranslate2

            factory = ctranslate2.Translator
        return factory

    def _build_translator(self, device: str, index: int, compute: str):
        """Construct a translator and record the device/compute it runs on."""
        translator = self._translator_ctor()(
            str(self._model_dir),
            device=device,
            device_index=index,
            compute_type=compute,
            inter_threads=self._cfg.inter_threads,
            intra_threads=self._cfg.intra_threads or 0,
            max_queued_batches=self._cfg.max_queued_batches,
        )
        self._device = device
        self._compute_type = compute
        return translator

    def _fallback_to_cpu(self, detail: str) -> None:
        """Announce the CUDA fallback and rebuild the translator on CPU int8."""
        logger.warning("MT cannot use CUDA; falling back to CPU int8: %s", detail)
        self._bus.publish(EngineStateChanged("mt", "fallback_cpu", detail))
        self._translator = self._build_translator(*_CPU_FALLBACK)

    def _run_batch(self, source, target_prefix, kwargs):
        """Call ``translate_batch``, falling back to CPU int8 once when CUDA
        is unusable.

        ``fallback_cpu`` is transient (like the load path), so a successful retry
        re-publishes ``("mt", "ready")`` with the new device; a failed retry
        propagates without a ready event.
        """
        try:
            return self._translator.translate_batch(
                source, target_prefix=target_prefix, **kwargs
            )
        except RuntimeError as exc:
            if not _is_cuda_unusable(exc):
                raise
            self._fallback_to_cpu(str(exc))
            results = self._translator.translate_batch(
                source, target_prefix=target_prefix, **kwargs
            )
            self._bus.publish(
                EngineStateChanged(
                    "mt", "ready", f"{self._device}:{self._compute_type}"
                )
            )
            return results
