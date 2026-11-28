"""Shared fakes for the Qwen3-ASR engine tests: a stand-in llama-server, the
engine harness around it and a tiny model folder."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from vrcc.core.bus import EventBus
from vrcc.core.config import SttConfig
from vrcc.core.events import EngineStateChanged
from vrcc.stt.qwen3_llama import Qwen3LlamaEngine
from vrcc.stt.registry import WHISPER_MODELS

REAL = WHISPER_MODELS["qwen3-asr-0.6b-q8"]
# Same spec with files small enough to create per test.
SPEC = replace(REAL, files=(("model.gguf", 8), ("mmproj.gguf", 8)))
MARKER = "<__media_test__>"
SPEECH = np.full(16000, 0.1, dtype=np.float32)

def reply(content, lp=-0.05, stop="eos", header=True):
    """A /completion reply; ``lp`` is the logprob of every transcript token."""
    probs = [{"token": "language", "logprob": -0.001}] if header else []
    probs += [{"token": "<asr_text>", "logprob": 0.0}] if header else []
    body = content.partition("<asr_text>")[2] or content
    probs += [{"token": ch, "logprob": lp} for ch in body]
    return {"content": content, "completion_probabilities": probs, "stop_type": stop}


class FakeServer:
    """llama-server stand-in: /health, /props and a scripted /completion."""

    def __init__(self, respond):
        self.respond = respond
        self.requests: list[dict] = []
        self.cmd: list[str] = []
        self.httpd = None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, payload):
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send({"media_marker": MARKER} if self.path == "/props" else {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                self._send(outer.respond(body))

        self._handler = Handler

    def launch(self, cmd, log):
        self.cmd = cmd
        port = int(cmd[cmd.index("--port") + 1])
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), self._handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return FakeProc(self)


class FakeProc:
    returncode = None

    def __init__(self, server):
        self.server = server
        self.alive = True

    def poll(self):
        return None if self.alive else 1

    def terminate(self):
        if self.alive:
            self.alive = False
            self.server.httpd.shutdown()
            self.server.httpd.server_close()

    kill = terminate

    def wait(self, timeout=None):
        return 0


def prompt_of(request):
    return request["prompt"]["prompt_string"]


def auto_then_forced(auto, forced=None):
    """Answer the auto request with ``auto``, a forced one with ``forced``."""
    def respond(body):
        if prompt_of(body).endswith("<asr_text>"):
            return forced
        return auto
    return respond


@pytest.fixture
def models(tmp_path):
    folder = tmp_path / "whisper" / SPEC.id
    folder.mkdir(parents=True)
    for name, size in SPEC.files:
        with open(folder / name, "wb") as fh:
            fh.truncate(size)
    server = tmp_path / "llama-server.exe"
    server.write_bytes(b"")
    return tmp_path, folder, str(server)


class Harness:
    def __init__(self, models, respond, **cfg):
        self.root, self.folder, server = models
        cfg.setdefault("device", "cpu")
        cfg.setdefault("source_language", "auto")
        self.fake = FakeServer(respond)
        self.bus = EventBus()
        self.events: list[EngineStateChanged] = []
        self.bus.subscribe(EngineStateChanged, self.events.append)
        self.engine = Qwen3LlamaEngine(
            SttConfig(**cfg), SPEC, self.folder, self.bus, self.root, server,
            launcher=self.fake.launch,
        )

    @property
    def states(self):
        return [e.state for e in self.events]


def make(models, respond, **cfg):
    h = Harness(models, respond, **cfg)
    h.engine.load()
    return h
