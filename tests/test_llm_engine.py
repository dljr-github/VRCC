"""LlmTranslateEngine against a stand-in llama-server (no model, no GPU)."""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from vrcc.core.bus import EventBus
from vrcc.core.config import TranslateConfig
from vrcc.core.events import EngineStateChanged
from vrcc.core.languages import get
from vrcc.translate import create_mt_engine, llm_engine, llm_proc
from vrcc.translate.llm_engine import LlmTranslateEngine
from vrcc.translate.llm_prompts import collapse_runaway, max_tokens_for, render_prompt
from vrcc.translate.registry import MT_MODELS

SPEC = MT_MODELS["hy-mt1.5-1.8b-q4"]
EN, JA, ZH, RU, SV = (get(n) for n in (
    "English", "Japanese", "Chinese Simplified", "Russian", "Swedish"))


class FakeServer:
    """llama-server stand-in: /health plus /v1/chat/completions that echoes the
    last line of the prompt, tagged with its target, after a short delay."""

    def __init__(self, reply=None, delay=0.0):
        self.requests: list[dict] = []
        self.in_flight = 0
        self.peak = 0
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with outer._lock:
                    outer.requests.append(body)
                    outer.in_flight += 1
                    outer.peak = max(outer.peak, outer.in_flight)
                time.sleep(delay)
                prompt = body["messages"][0]["content"]
                text = reply(prompt) if reply else "T:" + prompt.rsplit("\n", 1)[-1]
                with outer._lock:
                    outer.in_flight -= 1
                out = json.dumps({"choices": [{"message": {"content": text}}]})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(out.encode())

        self.httpd = None
        self._handler = Handler

    def launch(self, cmd, log):
        port = int(cmd[cmd.index("--port") + 1])
        self.cmd = cmd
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
        self.alive = False
        self.server.httpd.shutdown()
        self.server.httpd.server_close()

    kill = terminate

    def wait(self, timeout=None):
        return 0


@pytest.fixture
def models(tmp_path):
    folder = tmp_path / "mt" / SPEC.id
    folder.mkdir(parents=True)
    (folder / SPEC.gguf_file).write_bytes(b"gguf")
    server = tmp_path / "llama-server.exe"
    server.write_bytes(b"")
    (tmp_path / "ggml-cuda.dll").write_bytes(b"")
    return tmp_path, str(server)


def make(models, fake, bus=None, **cfg):
    root, server = models
    cfg.setdefault("llm_server_path", server)
    cfg.setdefault("device", "cpu")
    return LlmTranslateEngine(
        SPEC, root, TranslateConfig(**cfg), bus or EventBus(), launcher=fake.launch
    )


def test_prompts_use_the_chinese_instruction_when_either_side_is_chinese():
    assert render_prompt("hi", EN, ZH).startswith("将以下文本翻译为中文")
    assert render_prompt("你好", ZH, JA).startswith("将以下文本翻译为日语")
    english = render_prompt("hi", EN, JA)
    assert english.startswith("Translate the following segment into Japanese")
    assert english.endswith("\n\nhi")


def test_runaway_repeats_collapse_but_real_stutters_survive():
    assert collapse_runaway("хмхм" * 20) == "хмхмхм"
    assert collapse_runaway("a" * 40) == "aaa"
    assert collapse_runaway("Hmm hmm hmm") == "Hmm hmm hmm"
    assert collapse_runaway("ははは") == "ははは"
    assert collapse_runaway("100000 yen") == "100000 yen"
    assert collapse_runaway("0.00000001") == "0.00000001"
    assert collapse_runaway("a 5555555 b") == "a 5555555 b"
    assert collapse_runaway("zzzzzz100000") == "zzz100000"
    assert collapse_runaway("0 0 0 0 0 0") == "0 0 0 0 0 0"
    assert max_tokens_for("x" * 1000) == 256


def test_translate_sends_one_concurrent_greedy_request_per_target(models):
    fake = FakeServer(delay=0.3)
    eng = make(models, fake)
    eng.load()
    try:
        started = time.perf_counter()
        out = eng.translate("Hello", EN, [JA, ZH, RU])
        elapsed = time.perf_counter() - started
    finally:
        eng.unload()
    assert [name for name, _ in out] == ["Japanese", "Chinese Simplified", "Russian"]
    assert fake.peak == 3
    assert elapsed < 0.8
    body = fake.requests[0]
    assert body["temperature"] == 0.0 and body["top_k"] == 1
    assert body["repeat_penalty"] == 1.0
    assert "--parallel" in fake.cmd and fake.cmd[fake.cmd.index("--parallel") + 1] == "3"


def test_a_failed_gpu_start_with_a_backup_does_not_retry_on_the_cpu(
    models, monkeypatch
):
    monkeypatch.setattr(llm_engine, "resolved_device", lambda *a, **k: "cuda")
    fake = FakeServer()
    starts = []

    def dies(cmd, log):
        starts.append(cmd)
        proc = fake.launch(cmd, log)
        proc.terminate()
        return proc

    eng = make(models, fake, device="cuda")
    eng._launcher = dies
    eng.fail_fast = True
    with pytest.raises(RuntimeError):
        eng.load()
    assert len(starts) == 1


def test_translate_drops_source_unsupported_and_duplicate_targets(models):
    fake = FakeServer()
    eng = make(models, fake)
    eng.load()
    try:
        out = eng.translate("Hello", EN, [EN, SV, JA, JA])
    finally:
        eng.unload()
    assert [name for name, _ in out] == ["Japanese"]


def test_output_gets_cjk_punctuation_and_the_loop_guard(models):
    replies = {"Japanese": "こんにちは.", "Russian": "хм" * 40}

    def reply(prompt):
        return replies["Japanese" if "Japanese" in prompt else "Russian"]

    fake = FakeServer(reply=reply)
    eng = make(models, fake)
    eng.load()
    try:
        ja, ru = eng.translate("Hmm", EN, [JA, RU])
    finally:
        eng.unload()
    assert ja[1] == "こんにちは。"
    assert ru[1] == "хмхмхм"


def test_lifecycle_events_and_process_reaped(models):
    bus = EventBus()
    seen = []
    bus.subscribe(EngineStateChanged, seen.append)
    fake = FakeServer()
    eng = make(models, fake, bus)
    eng.load()
    eng.warm_up()
    proc = eng._proc
    eng.unload()
    eng.unload()
    assert not proc.alive
    assert [(e.engine, e.state) for e in seen][:2] == [("mt", "loading"), ("mt", "ready")]
    assert seen[1].detail == "llama.cpp cpu"
    with pytest.raises(RuntimeError, match="before a successful load"):
        eng.translate("x", EN, [JA])


def test_gpu_start_failure_falls_back_to_cpu_once(models, monkeypatch):
    monkeypatch.setattr(llm_engine, "resolved_device", lambda *a, **k: "cuda")
    bus = EventBus()
    seen = []
    bus.subscribe(EngineStateChanged, seen.append)
    fake = FakeServer()
    launches, cmds = [], []

    def launch(cmd, log):
        launches.append(cmd[cmd.index("--n-gpu-layers") + 1])
        cmds.append(cmd)
        if len(launches) == 1:
            dead = FakeProc(fake)
            dead.alive = False
            dead.returncode = 3
            return dead
        return fake.launch(cmd, log)

    root, server = models
    eng = LlmTranslateEngine(
        SPEC, root, TranslateConfig(llm_server_path=server), bus, launcher=launch
    )
    eng.load()
    eng.unload()
    assert launches == ["99", "0"]
    assert cmds[0][cmds[0].index("--device") + 1] == "CUDA0"
    assert cmds[1][cmds[1].index("--device") + 1] == "none"
    assert "--no-webui" in cmds[1]
    assert [e.state for e in seen] == ["loading", "fallback_cpu", "ready"]
    assert seen[-1].detail == "llama.cpp cpu"


def test_missing_binary_publishes_failed_and_raises(models, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    bus = EventBus()
    seen = []
    bus.subscribe(EngineStateChanged, seen.append)
    eng = LlmTranslateEngine(
        SPEC, tmp_path / "empty", TranslateConfig(), bus, launcher=FakeServer().launch
    )
    with pytest.raises(RuntimeError, match="llama-server was not found"):
        eng.load()
    assert seen[-1].state == "failed" and "llama-server" in seen[-1].detail


def test_missing_model_file_publishes_failed(models, tmp_path):
    root, server = models
    (root / "mt" / SPEC.id / SPEC.gguf_file).unlink()
    bus = EventBus()
    seen = []
    bus.subscribe(EngineStateChanged, seen.append)
    eng = make(models, FakeServer(), bus)
    with pytest.raises(RuntimeError, match="not downloaded"):
        eng.load()
    assert seen[-1].state == "failed"


def test_server_that_exits_at_once_fails_cleanly(models):
    fake = FakeServer()

    def launch(cmd, log):
        dead = FakeProc(fake)
        dead.alive = False
        dead.returncode = 1
        return dead

    root, server = models
    eng = LlmTranslateEngine(
        SPEC, root, TranslateConfig(llm_server_path=server, device="cpu"),
        EventBus(), launcher=launch,
    )
    with pytest.raises(RuntimeError, match="exited with code 1"):
        eng.load()


def test_a_failed_start_reports_the_last_server_log_line(models):
    fake = FakeServer()

    def launch(cmd, log):
        log.write(b"loading\nerror: unable to load model\n")
        log.flush()
        dead = FakeProc(fake)
        dead.alive = False
        dead.returncode = 1
        return dead

    root, server = models
    eng = LlmTranslateEngine(
        SPEC, root, TranslateConfig(llm_server_path=server, device="cpu"),
        EventBus(), launcher=launch,
    )
    with pytest.raises(RuntimeError, match="exited with code 1: error: unable"):
        eng.load()


def test_factory_builds_the_engine_for_the_llm_family(tmp_path):
    eng = create_mt_engine(SPEC, tmp_path, TranslateConfig(), EventBus())
    assert isinstance(eng, LlmTranslateEngine)


def test_server_lookup_order(tmp_path, monkeypatch):
    exe = tmp_path / "custom.exe"
    exe.write_bytes(b"")
    assert llm_proc.find_servers(str(exe), tmp_path) == [exe]
    assert llm_proc.find_servers(str(tmp_path / "nope.exe"), tmp_path) == []
    monkeypatch.setenv("PATH", "")
    assert llm_proc.find_servers("", tmp_path) == []
    downloaded = tmp_path / "llama-server" / llm_proc._SERVER_NAME
    downloaded.parent.mkdir()
    downloaded.write_bytes(b"")
    assert llm_proc.find_servers("", tmp_path) == [downloaded]


def test_frozen_build_resolves_the_bundled_server_after_the_download(
    tmp_path, monkeypatch
):
    app = tmp_path / "app"
    internal = app / "_internal"
    bundled = internal / "llama-server" / llm_proc._SERVER_NAME
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(b"")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(app / "VRCC.exe"))
    monkeypatch.setattr(sys, "_MEIPASS", str(internal), raising=False)
    models = tmp_path / "models"
    assert llm_proc.find_servers("", models) == [bundled]
    downloaded = models / "llama-server" / llm_proc._SERVER_NAME
    downloaded.parent.mkdir(parents=True)
    downloaded.write_bytes(b"")
    assert llm_proc.find_servers("", models) == [downloaded, bundled]
    monkeypatch.delattr(sys, "_MEIPASS")
    (app / "llama-server").mkdir()
    (app / "llama-server" / llm_proc._SERVER_NAME).write_bytes(b"")
    assert llm_proc.bundled_dir() == app / "llama-server"


def test_unfrozen_run_has_no_bundled_server():
    assert llm_proc.bundled_dir() is None


def test_next_server_is_tried_when_the_first_cannot_start(models, tmp_path, monkeypatch):
    root, _ = models
    first = root / "llama-server" / llm_proc._SERVER_NAME
    first.parent.mkdir()
    first.write_bytes(b"")
    second = tmp_path / "onpath" / llm_proc._SERVER_NAME
    second.parent.mkdir()
    second.write_bytes(b"")
    monkeypatch.setattr(llm_proc.shutil, "which", lambda _n: str(second))
    llm_proc.clear_server_cache()
    fake = FakeServer()
    started = []

    def launch(cmd, log):
        started.append(cmd[0])
        if len(started) == 1:
            dead = FakeProc(fake)
            dead.alive = False
            dead.returncode = 9
            return dead
        return fake.launch(cmd, log)

    eng = LlmTranslateEngine(
        SPEC, root, TranslateConfig(device="cpu"), EventBus(), launcher=launch
    )
    eng.load()
    eng.unload()
    assert started == [str(first), str(second)]


def test_gguf_lookup_accepts_the_bench_tool_location(tmp_path):
    assert llm_proc.find_gguf(SPEC, tmp_path) is None
    legacy = tmp_path / "llm" / "tencent--HY-MT1.5-1.8B-GGUF"
    legacy.mkdir(parents=True)
    (legacy / SPEC.gguf_file).write_bytes(b"x")
    assert llm_proc.find_gguf(SPEC, tmp_path) == legacy / SPEC.gguf_file


def test_start_and_stop_kill_a_real_child():
    proc = llm_proc.start(
        [sys.executable, "-c", "import time; time.sleep(60)"], None
    )
    assert proc.poll() is None
    llm_proc.stop(proc)
    assert proc.poll() is not None
