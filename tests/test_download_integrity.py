"""A download is installed only when whole and, for the pinned GGUF, matches
its size and SHA-256. No network: snapshot_download is replaced."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from vrcc.download import fetch_util, manager
from vrcc.translate import llm_proc
from vrcc.translate.registry import MT_MODELS

HY = MT_MODELS["hy-mt1.5-1.8b-q4"]
BODY = b"gguf-bytes" * 100
PINNED = replace(
    HY, gguf_size=len(BODY), gguf_sha256=hashlib.sha256(BODY).hexdigest()
)


@pytest.fixture(autouse=True)
def _no_server_install(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", "")
    folder = tmp_path / "llama-server"
    folder.mkdir()
    (folder / llm_proc._SERVER_NAME).write_bytes(b"")
    monkeypatch.setattr(manager.llm_release, "install", lambda *a: None)


def fake_snapshot(monkeypatch, body=BODY, fail_first=False):
    calls = []

    def snap(**kw):
        calls.append(kw)
        if fail_first and len(calls) == 1:
            raise OSError("primary down")
        out = Path(kw["local_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / HY.gguf_file).write_bytes(body)

    monkeypatch.setattr(manager, "snapshot_download", snap)
    return calls


def test_the_hy_mt_spec_is_pinned():
    assert len(HY.revision) == 40 and int(HY.revision, 16) >= 0
    assert len(HY.gguf_sha256) == 64 and int(HY.gguf_sha256, 16) >= 0
    assert HY.gguf_size > 10**9


def test_a_verified_gguf_is_installed_at_the_pinned_revision(tmp_path, make_dm, monkeypatch):
    calls = fake_snapshot(monkeypatch)
    dm = make_dm()
    dm.ensure_mt(PINNED)
    assert calls[0]["revision"] == PINNED.revision
    assert (tmp_path / "mt" / HY.id / HY.gguf_file).read_bytes() == BODY
    assert dm.is_mt_downloaded(PINNED)
    assert not fetch_util.stage_dir(tmp_path / "mt" / HY.id).exists()


def test_a_gguf_with_the_wrong_hash_is_refused_and_not_installed(tmp_path, make_dm, monkeypatch):
    fake_snapshot(monkeypatch, body=b"x" * len(BODY))
    dm = make_dm()
    with pytest.raises(RuntimeError, match="integrity"):
        dm.ensure_mt(PINNED)
    assert not dm.is_mt_downloaded(PINNED)
    assert not (tmp_path / "mt" / HY.id / HY.gguf_file).exists()


def test_a_truncated_gguf_is_refused(tmp_path, make_dm, monkeypatch):
    fake_snapshot(monkeypatch, body=BODY[:-1])
    dm = make_dm()
    with pytest.raises(RuntimeError, match="wrong size"):
        dm.ensure_mt(PINNED)
    assert not dm.is_mt_downloaded(PINNED)


def test_an_interrupted_gguf_download_is_never_installed(tmp_path, make_dm, monkeypatch):
    def snap(**kw):
        out = Path(kw["local_dir"])
        out.mkdir(parents=True)
        (out / HY.gguf_file).write_bytes(BODY[:10])
        raise OSError("connection reset")

    monkeypatch.setattr(manager, "snapshot_download", snap)
    monkeypatch.setattr(fetch_util.huggingface_hub.constants, "ENDPOINT", fetch_util.HF_MIRROR)
    dm = make_dm()
    with pytest.raises(OSError):
        dm.ensure_mt(PINNED)
    assert not dm.is_mt_downloaded(PINNED)
    assert not (tmp_path / "mt" / HY.id).exists()


def test_the_mirror_serves_a_hash_pinned_gguf(make_dm, monkeypatch):
    calls = fake_snapshot(monkeypatch, fail_first=True)
    make_dm().ensure_mt(PINNED)
    assert len(calls) == 2


def test_a_mirror_copy_with_the_wrong_hash_is_refused(make_dm, monkeypatch):
    fake_snapshot(monkeypatch, body=b"y" * len(BODY), fail_first=True)
    with pytest.raises(RuntimeError, match="integrity"):
        make_dm().ensure_mt(PINNED)


def test_the_mirror_is_refused_when_no_hash_is_pinned(make_dm, monkeypatch):
    calls = fake_snapshot(monkeypatch, fail_first=True)
    unpinned = replace(PINNED, gguf_sha256="")
    with pytest.raises(OSError, match="primary down"):
        make_dm().ensure_mt(unpinned)
    assert len(calls) == 1


def test_a_failed_ct2_download_leaves_no_installed_model(tmp_path, make_dm, monkeypatch):
    spec = MT_MODELS["nllb-600M-int8"]

    def snap(**kw):
        out = Path(kw["local_dir"])
        out.mkdir(parents=True)
        (out / "model.bin").write_bytes(b"half")
        raise OSError("connection reset")

    monkeypatch.setattr(manager, "snapshot_download", snap)
    monkeypatch.setattr(fetch_util.huggingface_hub.constants, "ENDPOINT", fetch_util.HF_MIRROR)
    dm = make_dm()
    with pytest.raises(OSError):
        dm.ensure_mt(spec)
    assert not dm.is_mt_downloaded(spec)
    assert not dm.mt_model_dir(spec).exists()


def test_a_finished_ct2_download_replaces_a_leftover_folder(tmp_path, make_dm, monkeypatch):
    spec = MT_MODELS["nllb-600M-int8"]
    old = tmp_path / "mt" / spec.id
    old.mkdir(parents=True)
    (old / "stale.txt").write_bytes(b"x")

    def snap(**kw):
        out = Path(kw["local_dir"])
        out.mkdir(parents=True)
        (out / "model.bin").write_bytes(b"m")
        (out / spec.spm_file).write_bytes(b"s")

    monkeypatch.setattr(manager, "snapshot_download", snap)
    dm = make_dm()
    dm.ensure_mt(spec)
    assert dm.is_mt_downloaded(spec)
    assert not (old / "stale.txt").exists()


def test_a_doomed_folder_that_cannot_be_cleared_does_not_block_the_next_delete(
    tmp_path, monkeypatch
):
    victim = tmp_path / "mt" / "m"
    victim.mkdir(parents=True)
    (victim / "f").write_bytes(b"x")
    monkeypatch.setattr(fetch_util.shutil, "rmtree", lambda *a, **k: None)
    fetch_util.remove_tree(victim)
    assert not victim.exists()
    victim.mkdir()
    fetch_util.remove_tree(victim)
    assert not victim.exists()
    assert len(list((tmp_path / "mt").glob("m.*.deleting"))) == 2


def test_startup_sweeps_leftover_deleting_folders(tmp_path, make_dm):
    for rel in ("mt/a.deleting", "whisper/b.1234abcd.deleting", "llama-server.deleting"):
        (tmp_path / rel).mkdir(parents=True)
    make_dm()
    assert not list(tmp_path.rglob("*.deleting"))
