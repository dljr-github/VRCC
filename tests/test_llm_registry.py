"""How the experimental llm-family model sits in the registry, the download
manager, the recommender and the Models-window labels."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from vrcc.core import recommend
from vrcc.core.bus import EventBus
from vrcc.download.manager import DownloadManager
from vrcc.gui import model_fit, model_labels
from vrcc.translate import llm_proc
from vrcc.translate.registry import MT_MODELS, collapses_onto, distinct_targets, lang_token
from vrcc.core.languages import get

SPEC = MT_MODELS["hy-mt1.5-1.8b-q4"]


def test_experimental_model_is_never_recommended():
    assert SPEC.experimental and SPEC.family == "llm"
    for tier, ids in recommend.MT_PREFERENCE.items():
        assert SPEC.id not in ids
    for tier, (_, mt) in recommend.PRESETS.items():
        assert not MT_MODELS[mt].experimental


def test_walk_of_downloaded_models_ignores_it():
    voice = recommend.WHISPER_PREFERENCE["gpu_high"][0]

    class DM:
        def is_whisper_downloaded(self, mid):
            return mid == voice

        def is_mt_downloaded(self, spec):
            # HY-MT counts as downloaded too, so only the preference list can
            # keep it out of the answer.
            return True

    whisper, mt = recommend.best_downloaded(DM(), translate=True, tier="gpu_high")
    assert whisper == voice
    assert mt == recommend.MT_PREFERENCE["gpu_high"][0]
    assert mt != SPEC.id


def test_llm_tokens_are_display_names_and_never_collapse():
    assert lang_token("llm", get("Chinese Traditional")) == "Chinese Traditional"
    assert collapses_onto("llm", "Chinese Traditional") is None
    out = distinct_targets("llm", [get("Chinese Simplified"), get("Chinese Traditional")])
    assert [t.display for t in out] == ["Chinese Simplified", "Chinese Traditional"]


def test_manager_sees_the_gguf_in_either_location(tmp_path, monkeypatch, make_dm):
    monkeypatch.setenv("PATH", "")
    server = tmp_path / "llama-server" / llm_proc._SERVER_NAME
    server.parent.mkdir()
    server.write_bytes(b"")
    dm = make_dm()
    assert not dm.is_mt_downloaded(SPEC)
    bench = tmp_path / "llm" / "tencent--HY-MT1.5-1.8B-GGUF"
    bench.mkdir(parents=True)
    (bench / SPEC.gguf_file).write_bytes(b"x")
    assert dm.is_mt_downloaded(SPEC)
    dm.delete("mt", SPEC.id)
    assert not dm.is_mt_downloaded(SPEC)
    own = tmp_path / "mt" / SPEC.id
    own.mkdir(parents=True)
    (own / SPEC.gguf_file).write_bytes(b"x")
    server.parent.mkdir()
    server.write_bytes(b"")
    assert dm.is_mt_downloaded(SPEC)


def test_ensure_mt_fetches_only_the_gguf(tmp_path, monkeypatch, make_dm):
    from vrcc.download import manager

    calls = []

    def fake_snapshot(**kw):
        calls.append(kw)
        target = Path(kw["local_dir"])
        target.mkdir(parents=True)
        (target / SPEC.gguf_file).write_bytes(b"x")

    monkeypatch.setattr(manager, "snapshot_download", fake_snapshot)
    monkeypatch.setattr(manager.llm_release, "install", lambda *a: None)
    dm = make_dm()
    spec = replace(SPEC, gguf_size=1, gguf_sha256=hashlib.sha256(b"x").hexdigest())
    dm.ensure_mt(spec)
    assert calls[0]["allow_patterns"] == [spec.gguf_file]
    assert calls[0]["repo_id"] == spec.repo
    assert Path(calls[0]["local_dir"]).name.endswith(".partial")
    assert not Path(calls[0]["local_dir"]).exists()
    dm.ensure_mt(spec)
    assert len(calls) == 1


def test_a_gguf_that_fails_its_hash_is_not_installed(tmp_path, monkeypatch, make_dm):
    from vrcc.download import manager

    def fake_snapshot(**kw):
        target = Path(kw["local_dir"])
        target.mkdir(parents=True)
        (target / SPEC.gguf_file).write_bytes(b"x")

    monkeypatch.setattr(manager, "snapshot_download", fake_snapshot)
    monkeypatch.setattr(manager.llm_release, "install", lambda *a: None)
    dm = make_dm()
    spec = replace(SPEC, gguf_size=1, gguf_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="integrity"):
        dm.ensure_mt(spec)
    assert not dm.is_mt_downloaded(spec)
    assert not (dm.mt_model_dir(spec) / spec.gguf_file).exists()


def test_labels_name_the_licence_gap_and_the_prompt_gates_the_download():
    assert model_labels.mt_display_name(SPEC.id) == "HY-MT1.5 1.8B"
    blurb = model_labels.model_blurb("mt", SPEC.id)
    assert "Recommended" in blurb and "South Korea" in blurb
    assert "South Korea" in model_fit.license_prompt(SPEC)
    assert model_fit.license_prompt(MT_MODELS["nllb-600M-int8"]) == ""


def test_row_note_warns_about_a_target_the_model_cannot_write():
    from vrcc.core.config import AppConfig

    cfg = AppConfig()
    cfg.translate.targets = ["Japanese", "Swedish"]
    note = model_fit.row_note(cfg, "mt", SPEC.id, "HY-MT1.5 1.8B", {})
    assert "Swedish" in note and "Japanese" not in note
    assert model_fit.row_note(cfg, "mt", "nllb-600M-int8", "NLLB", {}) == ""


@pytest.mark.parametrize("model_id", [i for i in MT_MODELS if i != SPEC.id])
def test_other_models_keep_ct2_layout(model_id):
    assert MT_MODELS[model_id].gguf_file == ""
    assert not MT_MODELS[model_id].experimental
