"""Download Chai-1 inference weights (models_v2 + conformers + ESM) into models/foundation/chai1/ (IPv4-forced)."""

from __future__ import annotations

import os
import socket
from pathlib import Path

import urllib3.util.connection as urllib3_cn

# Force IPv4 to avoid IPv6 connect hangs on Linux hosts without IPv6 routing
urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

from src.config import MODELS_DIR

CHAI_DIR = MODELS_DIR / "foundation" / "chai1"
os.environ["CHAI_DOWNLOADS_DIR"] = str(CHAI_DIR)
os.environ["HF_HOME"] = str(MODELS_DIR / "external" / "hf_cache")
os.environ["XDG_CACHE_HOME"] = str(MODELS_DIR / "external" / "xdg_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import requests
from chai_lab.utils import paths


def _dl(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 100_000:
        print(f"[SKIP] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    print(f"[GET] {dst.name} <- {url}", flush=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        last = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    got += len(chunk)
                    if got // (50 * 1024 * 1024) > last:
                        last = got // (50 * 1024 * 1024)
                        pct = f" ({100.0 * got / total:.1f}%)" if total else ""
                        print(f"    {got / 1e6:.0f} MB{pct}", flush=True)
    tmp.replace(dst)
    print(f"[OK]  {dst.name}: {dst.stat().st_size / 1e6:.1f} MB", flush=True)


def main() -> None:
    CHAI_DIR.mkdir(parents=True, exist_ok=True)
    _dl(paths.cached_conformers.url, paths.cached_conformers.path)
    for comp in (
        "feature_embedding.pt",
        "bond_loss_input_proj.pt",
        "token_embedder.pt",
        "trunk.pt",
        "confidence_head.pt",
        "diffusion_module.pt",
    ):
        _dl(paths.COMPONENT_URL.format(comp_key=comp), CHAI_DIR / "models_v2" / comp)

    # Download Chai-1 FP16 TorchScript ESM-2 3B from fast chaiassets CDN!
    from chai_lab.data.dataset.embeddings.esm import ESM_URL

    _dl(ESM_URL, CHAI_DIR / "esm" / "traced_sdpa_esm2_t36_3B_UR50D_fp16.pt")
    print("[OK]  Chai-1 weights + ESM 100% cached!", flush=True)


if __name__ == "__main__":
    main()
