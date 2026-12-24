"""Download Protenix-Mini-ESM (`protenix_mini_esm_v0.5.0`) + ESM2-3B + CCD caches into models/foundation/protenix/."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

os.environ.setdefault("LAYERNORM_TYPE", "torch")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from src.config import MODELS_DIR

ROOT = MODELS_DIR / "foundation" / "protenix"
os.environ["PROTENIX_ROOT_DIR"] = str(ROOT)

from protenix.web_service.dependency_url import URL


def _download(url: str, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        got = 0
        last_mb = 0
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            f.write(buf)
            got += len(buf)
            if got // (100 * 1024 * 1024) > last_mb:
                last_mb = got // (100 * 1024 * 1024)
                pct = f" ({100.0 * got / total:.1f}%)" if total else ""
                print(f"    {got / 1e6:.0f} MB{pct}", flush=True)
    tmp.replace(dst)


def main() -> None:
    targets = [
        ("ccd_components_file", ROOT / "common" / "components.cif"),
        ("ccd_components_rdkit_mol_file", ROOT / "common" / "components.cif.rdkit_mol.pkl"),
        ("protenix_mini_esm_v0.5.0", ROOT / "checkpoint" / "protenix_mini_esm_v0.5.0.pt"),
        ("esm2_t36_3B_UR50D", ROOT / "checkpoint" / "esm2_t36_3B_UR50D.pt"),
    ]
    for key, dst in targets:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.stat().st_size > 1_000_000:
            print(f"[SKIP] {key} already cached at {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
            continue
        url = URL[key]
        print(f"[GET] {key} -> {dst} ({url})", flush=True)
        _download(url, dst)
        print(f"[OK]  {key}: {dst.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
