"""Peak GPU memory of the llama-server process serving HY-MT1.5 (dev tool).

Runs the real :class:`LlmTranslateEngine` (same flags, three slots, same
context) and sends three-target translations while the process's dedicated GPU
memory is polled. One model per process, so the CUDA context is counted once.
Windows only: the figure comes from the "GPU Process Memory" counter via
typeperf, which is the only per-process number WDDM exposes.

    python tools/bench_hymt_vram.py --models-dir <models> [--rounds 20]

``<models>`` must hold ``llama-server/`` and the HY-MT GGUF.
"""

from __future__ import annotations

import argparse
import csv
import io
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vrcc.core.bus import EventBus
from vrcc.core.config import TranslateConfig
from vrcc.core.languages import get
from vrcc.translate.llm_engine import LlmTranslateEngine
from vrcc.translate.registry import MT_MODELS

SENTENCES = (
    "I was thinking we could meet at the world after the event ends.",
    "Can you hear me okay, the mic has been acting up all night.",
    "Thanks for the invite, I will be there in about ten minutes.",
)


def parse_typeperf(text: str) -> float:
    """Sum of the counter columns of a one-sample typeperf CSV, in MiB."""
    rows = [r for r in csv.reader(io.StringIO(text)) if r]
    if len(rows) < 2 or len(rows[1]) < 2 or not rows[1][0][:1].isdigit():
        return 0.0
    total = 0.0
    for cell in rows[1][1:]:
        try:
            total += float(cell)
        except ValueError:
            continue
    return total / (1 << 20)


def process_mib(pid: int) -> float:
    counter = rf"\GPU Process Memory(pid_{pid}_*)\Dedicated Usage"
    out = subprocess.run(
        ["typeperf", counter, "-sc", "1"], capture_output=True, text=True, timeout=15
    ).stdout
    return parse_typeperf(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True, type=Path)
    ap.add_argument("--model", default="hy-mt1.5-1.8b-q4")
    ap.add_argument("--rounds", type=int, default=20)
    args = ap.parse_args()

    spec = MT_MODELS[args.model]
    cfg = TranslateConfig(model=args.model, device="cuda")
    engine = LlmTranslateEngine(spec, args.models_dir, cfg, EventBus())
    engine.load()
    pid = engine._proc.pid
    samples: list[float] = []
    stop = threading.Event()

    def poll() -> None:
        while not stop.is_set():
            try:
                samples.append(process_mib(pid))
            except (subprocess.SubprocessError, OSError):
                pass
            stop.wait(0.3)

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        engine.warm_up()
        src = get("English")
        targets = [get(n) for n in ("Japanese", "Korean", "Chinese Simplified")]
        for i in range(args.rounds):
            engine.translate(SENTENCES[i % len(SENTENCES)], src, targets)
    finally:
        stop.set()
        thread.join(timeout=20)
        samples.append(process_mib(pid))
        device = engine._device
        engine.unload()
    print(f"device={device} samples={len(samples)} peak_mib={round(max(samples, default=0.0))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
