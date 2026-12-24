"""Download official Boltz-2 weights (mols.tar, boltz2_conf.ckpt, boltz2_aff.ckpt) into models/foundation/boltz2/."""

from __future__ import annotations

import os
import socket
import tarfile
import urllib.request
from pathlib import Path

from src.config import MODELS_DIR

# Force IPv4 to avoid IPv6 stalls on HuggingFace / CDN
_orig_getaddrinfo = socket.getaddrinfo


def _ipv4_getaddrinfo(*args, **kwargs):
    return [r for r in _orig_getaddrinfo(*args, **kwargs) if r[0] == socket.AF_INET]


socket.getaddrinfo = _ipv4_getaddrinfo

FILES = [
    ("mols.tar", "https://huggingface.co/boltz-community/boltz-2/resolve/main/mols.tar"),
    ("boltz2_aff.ckpt", "https://huggingface.co/boltz-community/boltz-2/resolve/main/boltz2_aff.ckpt"),
    ("boltz2_conf.ckpt", "https://huggingface.co/boltz-community/boltz-2/resolve/main/boltz2_conf.ckpt"),
]


def main() -> None:
    cache = MODELS_DIR / "foundation" / "boltz2"
    cache.mkdir(parents=True, exist_ok=True)
    for fname, url in FILES:
        dest = cache / fname
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"Already exists: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        else:
            tmp = cache / (fname + ".part")
            print(f"Downloading {url} -> {dest} ...", flush=True)
            urllib.request.urlretrieve(url, str(tmp))
            os.replace(tmp, dest)
            print(f"Done: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)

    mols_dir = cache / "mols"
    if not mols_dir.exists():
        print(f"Extracting {cache / 'mols.tar'} -> {cache} ...", flush=True)
        with tarfile.open(str(cache / "mols.tar"), "r") as tar:
            tar.extractall(cache)
        print("Extracted mols/", flush=True)


if __name__ == "__main__":
    main()
