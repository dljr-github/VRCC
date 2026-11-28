"""The llama-server path setting: cleaning, the stale-path guard in the download
manager, and loopback calls that ignore a proxy. No network, no model."""

from __future__ import annotations

import hashlib
import json
import threading
import urllib.request
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from vrcc.core.bus import EventBus
from vrcc.download import manager as manager_mod
from vrcc.download.manager import DownloadManager
from vrcc.stt.registry import WHISPER_MODELS
from vrcc.translate import llm_proc
from vrcc.translate.registry import MT_MODELS

SPEC = replace(
    MT_MODELS["hy-mt1.5-1.8b-q4"],
    gguf_size=1,
    gguf_sha256=hashlib.sha256(b"x").hexdigest(),
)
QWEN = WHISPER_MODELS["qwen3-asr-0.6b-q8"]


@pytest.fixture
def exe(tmp_path):
    path = tmp_path / "mine" / "llama-server.exe"
    path.parent.mkdir()
    path.write_bytes(b"")
    return path


def put_downloaded_server(root):
    path = root / "llama-server" / llm_proc._SERVER_NAME
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")
    return path


def put_gguf(root, folder=None):
    folder = folder or root / "mt" / SPEC.id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / SPEC.gguf_file).write_bytes(b"x")


def make_manager(root, hint, cuda=False):
    return DownloadManager(
        root, EventBus(), llm_server_hint=lambda: hint, cuda_probe=lambda: cuda
    )


@pytest.fixture
def no_downloads(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("a download started although the llama-server path is wrong")

    monkeypatch.setattr(manager_mod, "snapshot_download", forbidden)
    monkeypatch.setattr(manager_mod.llm_release, "install", forbidden)


# -- cleaning the setting ----------------------------------------------------------


@pytest.mark.parametrize(
    "raw, clean",
    [
        ("", ""),
        ("   ", ""),
        ('""', ""),
        (' " " ', ""),
        (r"  D:\tools\llama-server.exe  ", r"D:\tools\llama-server.exe"),
        (r' "D:\tools\llama-server.exe" ', r"D:\tools\llama-server.exe"),
        (r'"C:\Program Files\llama\llama-server.exe"', r"C:\Program Files\llama\llama-server.exe"),
    ],
)
def test_clean_server_path_drops_padding_and_explorer_quotes(raw, clean):
    assert llm_proc.clean_server_path(raw) == clean


@pytest.mark.parametrize("blank", [" ", "\t", '""', ' "" '])
def test_a_blank_setting_means_automatic(tmp_path, monkeypatch, blank):
    monkeypatch.setenv("PATH", "")
    downloaded = put_downloaded_server(tmp_path)
    found = llm_proc.find_servers(blank, tmp_path)
    assert found == llm_proc.find_servers("", tmp_path) == [downloaded]


@pytest.mark.parametrize("shape", ["{}", '"{}"', "  {}  ", ' "{}" '])
def test_a_quoted_or_padded_path_is_found(tmp_path, exe, shape):
    assert llm_proc.find_servers(shape.format(exe), tmp_path) == [exe]


def test_a_quoted_path_to_nothing_is_still_the_only_candidate(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    put_downloaded_server(tmp_path)
    missing = tmp_path / "gone.exe"
    assert llm_proc.find_servers(f'"{missing}"', tmp_path) == []


# -- the download manager ----------------------------------------------------------


@pytest.mark.parametrize("hint", [" ", '""'])
def test_a_blank_hint_does_not_hide_the_downloaded_server(tmp_path, monkeypatch, hint):
    monkeypatch.setenv("PATH", "")
    put_gguf(tmp_path)
    put_downloaded_server(tmp_path)
    assert make_manager(tmp_path, hint).is_mt_downloaded(SPEC)


@pytest.mark.parametrize("hint", [" ", '""'])
def test_a_blank_hint_keeps_the_gpu_rule_of_the_automatic_lookup(tmp_path, monkeypatch, hint):
    monkeypatch.setenv("PATH", "")
    put_gguf(tmp_path)
    server = put_downloaded_server(tmp_path)
    dm = make_manager(tmp_path, hint, cuda=True)
    assert not dm.is_mt_downloaded(SPEC)
    (server.parent / "ggml-cuda.dll").write_bytes(b"")
    assert dm.is_mt_downloaded(SPEC)


@pytest.mark.parametrize("hint", ["", " ", '""'])
def test_a_blank_hint_still_downloads_the_model_and_a_server(tmp_path, monkeypatch, hint):
    monkeypatch.setenv("PATH", "")
    calls = []

    def fake_snapshot(**kw):
        calls.append("gguf")
        put_gguf(tmp_path, Path(kw["local_dir"]))

    def fake_install(variant, models_dir, progress):
        calls.append(variant)
        put_downloaded_server(tmp_path)

    monkeypatch.setattr(manager_mod, "snapshot_download", fake_snapshot)
    monkeypatch.setattr(manager_mod.llm_release, "install", fake_install)
    dm = make_manager(tmp_path, hint)
    dm.ensure_mt(SPEC)
    assert calls == ["gguf", "cpu"]
    assert dm.is_mt_downloaded(SPEC)


def test_a_quoted_hint_to_a_real_file_counts(tmp_path, monkeypatch, exe):
    monkeypatch.setenv("PATH", "")
    put_gguf(tmp_path)
    assert make_manager(tmp_path, f'"{exe}"').is_mt_downloaded(SPEC)


@pytest.mark.parametrize("have_gguf", [False, True])
def test_a_wrong_path_stops_ensure_mt_before_any_download(
    tmp_path, monkeypatch, no_downloads, have_gguf
):
    monkeypatch.setenv("PATH", "")
    if have_gguf:
        put_gguf(tmp_path)
    wrong = tmp_path / "gone" / "llama-server.exe"
    dm = make_manager(tmp_path, f'  "{wrong}"  ')
    with pytest.raises(RuntimeError) as err:
        dm.ensure_mt(SPEC)
    assert str(err.value) == (
        f"The llama-server path in Settings does not point to a file: {wrong}. "
        "Correct it in Settings, Translation, or clear the field."
    )
    assert not dm.is_mt_downloaded(SPEC)


def test_a_folder_is_not_a_server_path(tmp_path, monkeypatch, no_downloads):
    monkeypatch.setenv("PATH", "")
    dm = make_manager(tmp_path, str(tmp_path))
    with pytest.raises(RuntimeError, match="does not point to a file"):
        dm.ensure_mt(SPEC)


def test_a_wrong_path_stops_ensure_whisper_before_any_download(
    tmp_path, monkeypatch, no_downloads
):
    monkeypatch.setenv("PATH", "")
    wrong = tmp_path / "gone" / "llama-server.exe"
    dm = make_manager(tmp_path, str(wrong))
    with pytest.raises(RuntimeError, match="does not point to a file") as err:
        dm.ensure_whisper(QWEN.id)
    assert str(wrong) in str(err.value)
    assert not dm.whisper_model_dir(QWEN.id).exists()


def test_a_working_path_fetches_the_model_and_never_installs_a_server(
    tmp_path, monkeypatch, exe
):
    monkeypatch.setenv("PATH", "")
    fetched = []

    def fake_snapshot(**kw):
        fetched.append(kw["allow_patterns"])
        put_gguf(tmp_path, Path(kw["local_dir"]))

    monkeypatch.setattr(manager_mod, "snapshot_download", fake_snapshot)
    monkeypatch.setattr(
        manager_mod.llm_release, "install", lambda *a: pytest.fail("a server was installed")
    )
    dm = make_manager(tmp_path, f'"{exe}"')
    dm.ensure_mt(SPEC)
    assert fetched == [[SPEC.gguf_file]]
    assert dm.is_mt_downloaded(SPEC)


# -- loopback calls and proxies ----------------------------------------------------


class _Reply(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"status": "ok"})

    def do_POST(self):
        sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._send({"got": sent})


def test_loopback_calls_ignore_a_proxy_in_the_environment(monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(urllib.request, "_opener", None)
    httpd = HTTPServer(("127.0.0.1", 0), _Reply)
    threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    ).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        with pytest.raises(OSError):
            urllib.request.urlopen(f"{base}/health", timeout=3)
        assert llm_proc.get_json(f"{base}/health", 3) == {"status": "ok"}
        reply = llm_proc.post_json(f"{base}/completion", {"prompt": "hi"}, 3)
        assert reply == {"got": {"prompt": "hi"}}
    finally:
        httpd.shutdown()
        httpd.server_close()
