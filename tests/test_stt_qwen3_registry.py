"""How the experimental Qwen3-ASR models sit in the registry, the download
manager, the recommender, the fit warnings and the labels."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

from vrcc.core import hardware, recommend
from vrcc.core.bench_tables import LLAMA_STT_VRAM_MB
from vrcc.core.bus import EventBus
from vrcc.core.config import AppConfig
from vrcc.core.events import DownloadProgress
from vrcc.download import manager
from vrcc.download.manager import DownloadManager
from vrcc.gui import model_fit, model_labels, model_prompts
from vrcc.stt.registry import WHISPER_MODELS
from vrcc.translate import llm_proc
from vrcc.translate.registry import MT_MODELS

IDS = ("qwen3-asr-1.7b-q8", "qwen3-asr-0.6b-q8")


@pytest.mark.parametrize("model_id", IDS)
def test_spec_is_pinned_experimental_and_licensed(model_id):
    spec = WHISPER_MODELS[model_id]
    assert spec.experimental and spec.uses_llama_server and spec.fixed_decoding
    assert not spec.runs_on_onnxruntime
    assert spec.repo.startswith("ggml-org/Qwen3-ASR-")
    assert re.fullmatch(r"[0-9a-f]{40}", spec.revision)
    assert len(spec.files) == 2 and all(size > 0 for _, size in spec.files)
    assert spec.license == "Apache-2.0" and "Apache-2.0" in spec.label
    assert spec.size_mb == round(sum(size for _, size in spec.files) / 1e6)
    assert spec.languages == ("en", "ja", "ko", "zh")
    assert spec.auto_language and spec.reports_language


def test_only_the_new_models_are_experimental():
    assert {m for m, s in WHISPER_MODELS.items() if s.experimental} == set(IDS)


@pytest.mark.parametrize("tier", ["gpu_high", "gpu_low", "cpu"])
def test_experimental_models_are_never_recommended(tier):
    for model_id in IDS:
        assert model_id not in recommend.WHISPER_PREFERENCE[tier]
        for languages in ((), ("ja",), ("en",), ("ja", "ko", "zh", "en")):
            ranked = recommend._rank_whisper(tier, languages=languages)
            assert model_id not in ranked
    assert recommend.PRESETS[tier][0] not in IDS


def test_the_walk_of_downloaded_models_ignores_them():
    class DM:
        def is_whisper_downloaded(self, model_id):
            return model_id in IDS

        def is_mt_downloaded(self, spec):
            return False

    assert recommend.best_downloaded(DM(), translate=False, tier="gpu_high") == (None, None)


def test_auto_device_keeps_the_model_on_the_graphics_card(monkeypatch):
    monkeypatch.setattr(hardware, "can_run_cuda", lambda: True)
    assert hardware.resolved_device("auto", 0, IDS[0]) == "cuda"
    assert hardware.resolved_device("auto", 0, "sense-voice-small") == "cpu"


# -- download manager -----------------------------------------------------------


@pytest.fixture
def server_dir(tmp_path):
    folder = tmp_path / "llama-server"
    folder.mkdir()
    (folder / llm_proc._SERVER_NAME).write_bytes(b"")
    return folder


# The two models' real files total about 3.5 GB and truncate() allocates that
# in full on NTFS, so these tests use the real names at tiny sizes. The manager
# checks sizes against its own registry lookup, which must see the tiny specs.
@pytest.fixture
def tiny_specs(monkeypatch):
    for model_id in IDS:
        spec = WHISPER_MODELS[model_id]
        files = tuple((name, 8 * n) for n, (name, _) in enumerate(spec.files, 1))
        monkeypatch.setitem(WHISPER_MODELS, model_id, replace(spec, files=files))


def _write_files(target, spec, short=None):
    target.mkdir(parents=True, exist_ok=True)
    for name, size in spec.files:
        with open(target / name, "wb") as fh:
            fh.truncate(size - 1 if name == short else size)


def _manager(make_dm, monkeypatch):
    monkeypatch.setenv("PATH", "")
    return make_dm()


def test_downloaded_needs_both_whole_files_and_a_server(
    tmp_path, monkeypatch, server_dir, make_dm, tiny_specs
):
    spec = WHISPER_MODELS[IDS[1]]
    dm = _manager(make_dm, monkeypatch)
    target = dm.whisper_model_dir(spec.id)
    assert not dm.is_whisper_downloaded(spec.id)
    _write_files(target, spec, short=spec.files[0][0])
    assert not dm.is_whisper_downloaded(spec.id)
    _write_files(target, spec)
    assert dm.is_whisper_downloaded(spec.id)
    (server_dir / llm_proc._SERVER_NAME).unlink()
    assert not dm.is_whisper_downloaded(spec.id)


def test_a_cpu_server_does_not_count_on_a_machine_that_qualifies_for_cuda(
    tmp_path, monkeypatch, server_dir, make_dm, tiny_specs
):
    spec = WHISPER_MODELS[IDS[1]]
    monkeypatch.setenv("PATH", "")
    dm = make_dm(cuda=True)
    _write_files(dm.whisper_model_dir(spec.id), spec)
    assert not dm.is_whisper_downloaded(spec.id)
    (server_dir / "ggml-cuda.dll").write_bytes(b"")
    assert dm.is_whisper_downloaded(spec.id)


def test_ensure_whisper_fetches_the_pinned_files_and_the_server(
    tmp_path, monkeypatch, make_dm, tiny_specs
):
    spec = WHISPER_MODELS[IDS[1]]
    calls, installs = [], []
    events = []
    bus = EventBus()
    bus.subscribe(DownloadProgress, events.append)

    def fake_snapshot(**kw):
        calls.append(kw)
        _write_files(tmp_path / "whisper" / spec.id, spec)

    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(manager, "snapshot_download", fake_snapshot)
    monkeypatch.setattr(manager.llm_release, "install", lambda *a: installs.append(a))
    dm = make_dm(bus, cuda=True)
    dm.ensure_whisper(spec.id)
    (call,) = calls
    assert call["repo_id"] == spec.repo and call["revision"] == spec.revision
    assert call["allow_patterns"] == [name for name, _ in spec.files]
    assert installs and installs[0][0] == "cuda"
    assert events[-1].done


def test_ensure_whisper_skips_what_is_already_whole(
    tmp_path, monkeypatch, server_dir, make_dm, tiny_specs
):
    spec = WHISPER_MODELS[IDS[1]]
    monkeypatch.setenv("PATH", "")
    calls = []
    monkeypatch.setattr(manager, "snapshot_download", lambda **kw: calls.append(kw))
    dm = make_dm()
    _write_files(dm.whisper_model_dir(spec.id), spec)
    dm.ensure_whisper(spec.id)
    assert calls == []


def test_ensure_whisper_refetches_only_the_short_file(
    tmp_path, monkeypatch, server_dir, make_dm, tiny_specs
):
    spec = WHISPER_MODELS[IDS[1]]
    monkeypatch.setenv("PATH", "")
    calls = []

    def fake_snapshot(**kw):
        calls.append(kw)
        _write_files(tmp_path / "whisper" / spec.id, spec)

    monkeypatch.setattr(manager, "snapshot_download", fake_snapshot)
    dm = make_dm()
    _write_files(dm.whisper_model_dir(spec.id), spec, short=spec.files[1][0])
    dm.ensure_whisper(spec.id)
    assert calls[0]["allow_patterns"] == [spec.files[1][0]]


def test_a_file_of_the_wrong_size_after_download_is_an_error(
    tmp_path, monkeypatch, make_dm, tiny_specs
):
    spec = WHISPER_MODELS[IDS[1]]
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(
        manager, "snapshot_download",
        lambda **kw: _write_files(tmp_path / "whisper" / spec.id, spec, short=spec.files[0][0]),
    )
    dm = make_dm()
    with pytest.raises(RuntimeError, match="wrong size"):
        dm.ensure_whisper(spec.id)


def test_deleting_the_model_keeps_the_shared_server(
    tmp_path, monkeypatch, server_dir, make_dm, tiny_specs
):
    spec = WHISPER_MODELS[IDS[1]]
    hy = MT_MODELS["hy-mt1.5-1.8b-q4"]
    dm = _manager(make_dm, monkeypatch)
    _write_files(dm.whisper_model_dir(spec.id), spec)
    (tmp_path / "mt" / hy.id).mkdir(parents=True)
    (tmp_path / "mt" / hy.id / hy.gguf_file).write_bytes(b"x")
    dm.delete("whisper", spec.id)
    assert not dm.whisper_model_dir(spec.id).exists()
    assert (server_dir / llm_proc._SERVER_NAME).is_file()


# -- labels, fit and language greying --------------------------------------------


def test_labels_name_the_licence_and_the_status():
    name = model_labels.whisper_display_name(IDS[0])
    assert name == "Qwen3-ASR 1.7B (experimental, Apache-2.0)"
    blurb = model_labels.model_blurb("whisper", IDS[0])
    assert blurb.startswith("Experimental") and "GB" in blurb
    assert "Chinese, Japanese, Korean and English only" in blurb


def test_download_prompt_states_the_licence_and_the_graphics_card_need():
    text = model_fit.license_prompt(WHISPER_MODELS[IDS[0]])
    assert "Apache-2.0" in text and "NVIDIA" in text and "processor" in text
    assert model_fit.license_prompt(WHISPER_MODELS["small"]) == ""


def test_measured_peaks_cover_both_sizes():
    assert set(LLAMA_STT_VRAM_MB) == set(IDS)
    assert LLAMA_STT_VRAM_MB[IDS[0]] > LLAMA_STT_VRAM_MB[IDS[1]]


def test_fit_warning_uses_the_measured_peak(monkeypatch):
    monkeypatch.setattr(model_fit, "_resolved_compute", lambda *a: "int8_float16")
    big, small = (WHISPER_MODELS[i] for i in IDS)
    monkeypatch.setattr(hardware, "total_vram_bytes", lambda index=0: 12 * 1024**3)
    assert model_fit.vram_warning(big.size_mb, "cuda", big.id) is not None
    assert model_fit.vram_warning(small.size_mb, "cuda", small.id) is None
    monkeypatch.setattr(hardware, "total_vram_bytes", lambda index=0: 24 * 1024**3)
    assert model_fit.vram_warning(big.size_mb, "cuda", big.id) is None


def test_fit_notes_reach_the_models_window(monkeypatch):
    monkeypatch.setattr(model_fit, "_resolved_compute", lambda *a: "int8_float16")
    monkeypatch.setattr(hardware, "can_run_cuda", lambda: True)
    monkeypatch.setattr(hardware, "total_vram_bytes", lambda index=0: 12 * 1024**3)
    cfg = AppConfig()
    assert IDS[0] in model_fit.fit_notes(cfg)


@pytest.mark.parametrize(
    "source, unsupported",
    [("Japanese", False), ("Chinese Traditional", False), ("English", False),
     ("Spanish", True), ("Ukrainian", True), ("auto", False)],
)
def test_languages_outside_the_measured_four_are_unsupported(source, unsupported):
    cfg = AppConfig()
    cfg.stt.model = IDS[0]
    cfg.stt.source_language = source
    cfg.translate.enabled = True
    assert model_prompts.unsupported_stored_language(cfg) is unsupported


def test_deleting_hy_mt_keeps_the_server_qwen_still_needs(
    tmp_path, monkeypatch, server_dir, make_dm, tiny_specs
):
    spec = WHISPER_MODELS[IDS[1]]
    hy = MT_MODELS["hy-mt1.5-1.8b-q4"]
    dm = _manager(make_dm, monkeypatch)
    _write_files(dm.whisper_model_dir(spec.id), spec)
    (tmp_path / "mt" / hy.id).mkdir(parents=True)
    dm.delete("mt", hy.id)
    assert (server_dir / llm_proc._SERVER_NAME).is_file()
    assert dm.is_whisper_downloaded(spec.id)
    dm.delete("whisper", spec.id)
    assert not server_dir.exists()
