"""Reloader.release: unloading the engine that holds a model's files open
before the Models window deletes them."""

from __future__ import annotations


class _Pipe:
    def __init__(self, stt=None, mt=None):
        self.stt, self.mt = stt, mt

    def detach_stt(self):
        engine, self.stt = self.stt, None
        return engine

    def detach_mt(self):
        engine, self.mt = self.mt, None
        return engine

    def set_stt(self, engine):
        self.stt = engine

    def set_mt(self, engine):
        self.mt = engine


class _Eng:
    unloaded = False

    def unload(self):
        self.unloaded = True


def _release_reloader(pipe, loaded, loader_alive=None):
    from vrcc.core.reloading import _Reloader

    return _Reloader(
        pipeline=pipe, build=lambda k, t: (None, None), load=lambda e: None,
        set_swapping=lambda v: None, set_status=lambda *a, **k: None,
        marshal=lambda fn: fn(), spawn=lambda fn: fn(), bus=None, loaded=loaded,
        loader_alive=loader_alive,
    )


def test_release_unloads_the_engine_running_that_model_before_a_delete():
    stt, mt = _Eng(), _Eng()
    pipe = _Pipe(stt, mt)
    r = _release_reloader(pipe, {"stt": "qwen3", "mt": "hy-mt"})
    r.release("whisper", "qwen3")
    assert stt.unloaded and pipe.stt is None
    assert not mt.unloaded and pipe.mt is mt
    r.release("mt", "hy-mt")
    assert mt.unloaded and pipe.mt is None


def test_release_leaves_an_engine_running_a_different_model_alone():
    mt = _Eng()
    pipe = _Pipe(None, mt)
    r = _release_reloader(pipe, {"stt": "small", "mt": "nllb"})
    r.release("mt", "hy-mt")
    assert not mt.unloaded and pipe.mt is mt


def test_release_refuses_during_a_swap_and_a_later_pick_still_swaps():
    import pytest

    pipe = _Pipe(_Eng(), None)
    r = _release_reloader(pipe, {"stt": "qwen3", "mt": None})
    r._busy = True
    with pytest.raises(RuntimeError, match="still loading or switching"):
        r.release("whisper", "qwen3")
    r._busy = False
    r.release("whisper", "qwen3")
    built = []
    r._build = lambda kind, target: (built.append(target) or _Eng(), target)
    r.request("stt", "qwen3")
    assert built == ["qwen3"]


def test_release_refuses_while_the_startup_loader_owns_the_engines():
    import pytest

    stt = _Eng()
    pipe = _Pipe(stt, None)
    alive = [True]
    r = _release_reloader(pipe, {"stt": "qwen3", "mt": None}, lambda: alive[0])
    with pytest.raises(RuntimeError, match="still loading"):
        r.release("whisper", "qwen3")
    assert not stt.unloaded and pipe.stt is stt
    alive[0] = False
    r.release("whisper", "qwen3")
    assert stt.unloaded


def test_the_models_window_is_given_the_reloader_release():
    from pathlib import Path

    import vrcc.app

    source = Path(vrcc.app.__file__).read_text(encoding="utf-8")
    assert "release_engines=reloader.release" in source
    assert "loader_alive=lambda: loader.is_alive()" in source
