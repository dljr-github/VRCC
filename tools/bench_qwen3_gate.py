"""Measure the transcript logprob gate of the Qwen3-ASR engine (dev tool).

Runs the real engine on FLEURS sentences and on audio that holds no speech,
and prints how the mean token logprob of the auto-language decode separates
them. ``vrcc.stt.qwen3_llama._MIN_MEAN_LOGPROB`` comes from this output.

Sets, per language (ja, ko, zh):
- speech: 1.8 s cut starting 0.1 s before the first speech (the frame where
  the level first passes three times the 10th percentile and 15% of the 95th).
- lead-in: the audio before that onset when it lasts at least 0.5 s. It is
  room noise, but a quiet start of the sentence can land in it, so a share of
  its text may be real words.
Plus 10 clips each of digital silence and white noise at -50 and -35 dBFS.

    python tools/bench_qwen3_gate.py --models-dir <models> --size 1.7b \\
        --fleurs <fleurs dir> [--server llama-server.exe]

``<models>`` must hold ``whisper/qwen3-asr-<size>-q8`` (the Models window or
DownloadManager.ensure_whisper puts it there).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vrcc.core.bus import EventBus  # noqa: E402
from vrcc.core.config import SttConfig  # noqa: E402
from vrcc.stt import create_stt_engine  # noqa: E402
from vrcc.stt.qwen3_protocol import SAMPLE_RATE  # noqa: E402

CUT = int(1.8 * SAMPLE_RATE)
LOCALES = {"ja": "ja_jp", "ko": "ko_kr", "zh": "cmn_hans_cn"}
THRESHOLDS = (-0.3, -0.4, -0.5, -0.6, -0.8)


def onset(audio: np.ndarray) -> int:
    frames = len(audio) // 320
    level = np.sqrt((audio[: frames * 320].reshape(frames, 320) ** 2).mean(1))
    floor = np.percentile(level, 10)
    limit = max(3 * floor, 0.15 * np.percentile(level, 95))
    return int(np.argmax(level > limit)) * 320


def load_clips(folder: Path, count: int) -> list[np.ndarray]:
    import soundfile

    rows, seen = [], set()
    for line in (folder / "test.tsv").read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) >= 3 and cols[0] not in seen:
            seen.add(cols[0])
            rows.append(cols[1])
    picked = [rows[i * len(rows) // count] for i in range(count)]
    return [soundfile.read(folder / "test" / name, dtype="float32")[0] for name in picked]


def build_sets(fleurs: Path, count: int) -> tuple[list, list, dict]:
    speech, lead_in, synthetic = [], [], {}
    for locale in LOCALES.values():
        for clip in load_clips(fleurs / locale, count):
            start = max(0, onset(clip) - 1600)
            speech.append(clip[start:start + CUT])
            if start >= 8000:
                lead_in.append(clip[:start])
    rng = np.random.default_rng(1)
    synthetic["silence"] = [np.zeros(CUT, np.float32)] * 10
    for db in (-50, -35):
        scale = 10 ** (db / 20)
        synthetic[f"white {db} dBFS"] = [
            (rng.standard_normal(CUT) * scale / 2).astype(np.float32) for _ in range(10)
        ]
    return speech, lead_in, synthetic


def summarise(label: str, replies: list) -> list[float]:
    texts = [r for r in replies if r.language is not None and r.text]
    means = [r.mean_logprob for r in texts if r.mean_logprob is not None]
    quant = np.percentile(means, [0, 10, 50, 90, 100]).round(3).tolist() if means else None
    print(f"{label}: {len(replies)} clips, {len(texts)} with text, "
          f"mean logprob min/p10/p50/p90/max {quant}")
    return means


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models-dir", type=Path, required=True)
    ap.add_argument("--size", choices=("1.7b", "0.6b"), default="1.7b")
    ap.add_argument("--fleurs", type=Path, required=True)
    ap.add_argument("--clips", type=int, default=40, help="sentences per language")
    ap.add_argument("--server", default="")
    args = ap.parse_args()

    model_id = f"qwen3-asr-{args.size}-q8"
    cfg = SttConfig(model=model_id, device="cuda", source_language="auto")
    engine = create_stt_engine(
        cfg, args.models_dir / "whisper" / model_id, EventBus(),
        models_dir=args.models_dir, server_path=args.server
    )
    engine.load()
    try:
        engine.warm_up()
        speech, lead_in, synthetic = build_sets(args.fleurs, args.clips)
        speech_means = summarise("speech", [engine.decode_raw(a, None) for a in speech])
        lead_means = summarise("lead-in", [engine.decode_raw(a, None) for a in lead_in])
        for label, clips in synthetic.items():
            summarise(label, [engine.decode_raw(a, None) for a in clips])
        for t in THRESHOLDS:
            print(f"gate {t}: speech dropped {sum(m < t for m in speech_means)}"
                  f"/{len(speech_means)}, lead-in text kept "
                  f"{sum(m >= t for m in lead_means)}/{len(lead_means)}")
    finally:
        engine.unload()


if __name__ == "__main__":
    main()
