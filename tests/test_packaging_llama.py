"""Packaging guard for the bundled llama.cpp folder.

packaging/fetch_llama_server.py stages the pinned CPU build that vrcc.spec
bundles. llama.cpp is MIT licensed, so its notice has to travel with the
binaries, and the upstream CPU archive carries none. The script copies
packaging/LICENSE-llama.cpp in beside llama-server.exe. These tests run its
main() against a stand-in for the download.
"""

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

_PACKAGING = Path(__file__).resolve().parent.parent / "packaging"
_SCRIPT = _PACKAGING / "fetch_llama_server.py"
_LICENSE = _PACKAGING / "LICENSE-llama.cpp"

# A stand-in for the extracted upstream CPU archive: what llama-server loads,
# the OpenMP license the script keeps, and two files it drops.
_UPSTREAM_FILES = (
    "llama-server.exe",
    "ggml.dll",
    "llama.dll",
    "mtmd.dll",
    "ggml-rpc-server.exe",
    "some-other-tool.exe",
    "LICENSE-LLVM-OpenMP",
)
_STAGED_FILES = {
    "llama-server.exe",
    "ggml.dll",
    "llama.dll",
    "mtmd.dll",
    "LICENSE-LLVM-OpenMP",
    "LICENSE-llama.cpp",
}


def _fake_install(variant, out, progress):
    assert variant == "cpu", "the release bundles the CPU build"
    folder = out / "llama-server"
    folder.mkdir()
    for name in _UPSTREAM_FILES:
        (folder / name).write_bytes(b"")
    return folder / "llama-server.exe"


@pytest.fixture
def fetch(tmp_path, monkeypatch):
    """The fetch script with HERE moved into tmp_path and no download, so
    main() never touches the repo's packaging/_llama.

    The script registers its llm_release copy under a bare name in
    sys.modules. The placeholder lets monkeypatch remove that entry again.
    Bytecode writing is off so loading the script leaves no __pycache__ in
    packaging/.
    """
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setitem(sys.modules, "llm_release", None)
    spec = importlib.util.spec_from_file_location("fetch_llama_server", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "HERE", tmp_path)
    monkeypatch.setattr(module.llm_release, "install", _fake_install)
    shutil.copyfile(_LICENSE, tmp_path / _LICENSE.name)
    return module


def test_main_keeps_what_llama_server_loads_and_adds_the_license(fetch, tmp_path):
    fetch.main()
    staged = tmp_path / "_llama" / "llama-server"
    assert {p.name for p in staged.iterdir()} == _STAGED_FILES


def test_main_ships_the_license_text_unchanged(fetch, tmp_path):
    fetch.main()
    shipped = (tmp_path / "_llama" / "llama-server" / "LICENSE-llama.cpp").read_bytes()
    assert shipped == _LICENSE.read_bytes()
    assert shipped.startswith(b"MIT License")


def test_main_fails_when_the_license_file_is_missing(fetch, tmp_path):
    (tmp_path / "LICENSE-llama.cpp").unlink()
    with pytest.raises(FileNotFoundError, match="LICENSE-llama"):
        fetch.main()
