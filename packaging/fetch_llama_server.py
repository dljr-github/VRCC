"""Fetch the pinned llama.cpp CPU build that vrcc.spec bundles.

Run before PyInstaller (release.yml does). Writes packaging/_llama/llama-server,
keeping only what llama-server loads. It also stages the llama.cpp license
text, because the MIT terms require the notice to ship with the binaries and
the upstream CPU archive has none. The CUDA build is not bundled: with its
runtime it is 597 MB, which would push the CUDA zip past GitHub's 2 GiB asset
limit, so the app downloads it on demand instead.
"""

import importlib.util
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "llm_release", HERE.parent / "vrcc" / "translate" / "llm_release.py"
)
llm_release = importlib.util.module_from_spec(_spec)
sys.modules["llm_release"] = llm_release
_spec.loader.exec_module(llm_release)

KEEP_PREFIXES = ("llama-server", "ggml", "llama.dll", "llama-common", "mtmd", "libomp", "LICENSE")


def main() -> None:
    out = HERE / "_llama"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    server = llm_release.install("cpu", out, lambda done, total: None)
    for item in server.parent.iterdir():
        if not item.name.startswith(KEEP_PREFIXES) or item.name == "ggml-rpc-server.exe":
            item.unlink()
    shutil.copyfile(HERE / "LICENSE-llama.cpp", server.parent / "LICENSE-llama.cpp")
    print(f"bundled llama-server {llm_release.TAG}: {server.parent}")


if __name__ == "__main__":
    main()
