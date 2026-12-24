"""Pre-download weights for Causilo 1.5, NVIDIA Kumo-Tabular Large, and Google TabFM 1.0 into models/external/."""

from __future__ import annotations

import faulthandler
import os
import socket
import sys
import time
import traceback
from pathlib import Path

# Force IPv4 to avoid Python socket.create_connection hanging on IPv6 before fallback
_orig_getaddrinfo = socket.getaddrinfo


def _ipv4_getaddrinfo(host, port, family=0, *args, **kwargs):
    return _orig_getaddrinfo(host, port, socket.AF_INET, *args, **kwargs)


socket.getaddrinfo = _ipv4_getaddrinfo

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "30"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "15"

ROOT = Path(__file__).resolve().parents[2]
os.environ["HF_HOME"] = str(ROOT / "models" / "external" / "hf_cache")
os.environ["XDG_CACHE_HOME"] = str(ROOT / "models" / "external" / "xdg_cache")

faulthandler.dump_traceback_later(20, repeat=True, file=sys.stderr)

import huggingface_hub.constants as hf_const

hf_const.HF_HUB_DISABLE_XET = True
print(f"HF_HOME={hf_const.HF_HOME} | HF_HUB_CACHE={hf_const.HF_HUB_CACHE} | DISABLE_XET={hf_const.HF_HUB_DISABLE_XET}", flush=True)


def main() -> None:
    print("\n1. Downloading Causilo 1.5 (reg + clf)...", flush=True)
    t0 = time.monotonic()
    try:
        import causilo

        causilo.load_pretrained_model("regression", model_version="1.5", device="cpu")
        print(f"  Causilo 1.5 reg OK ({time.monotonic()-t0:.1f}s)", flush=True)
        t1 = time.monotonic()
        causilo.load_pretrained_model("classification", model_version="1.5", device="cpu")
        print(f"  Causilo 1.5 clf OK ({time.monotonic()-t1:.1f}s)", flush=True)
    except Exception as e:
        print(f"  Causilo err: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()

    print("\n2. Downloading NVIDIA Kumo-Tabular large (reg + clf)...", flush=True)
    t0 = time.monotonic()
    try:
        import sdm

        sdm.models.KumoTabular(task="regression", size="large", pretrained=True, device="cpu")
        print(f"  Kumo-Tabular reg OK ({time.monotonic()-t0:.1f}s)", flush=True)
        t1 = time.monotonic()
        sdm.models.KumoTabular(task="classification", size="large", pretrained=True, device="cpu")
        print(f"  Kumo-Tabular clf OK ({time.monotonic()-t1:.1f}s)", flush=True)
    except Exception as e:
        print(f"  Kumo-Tabular err: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()

    print("\n3. Downloading Google TabFM 1.0 PyTorch (reg + clf)...", flush=True)
    t0 = time.monotonic()
    try:
        from tabfm import tabfm_v1_0_0_pytorch

        tabfm_v1_0_0_pytorch.load(model_type="regression")
        print(f"  TabFM reg OK ({time.monotonic()-t0:.1f}s)", flush=True)
        t1 = time.monotonic()
        tabfm_v1_0_0_pytorch.load(model_type="classification")
        print(f"  TabFM clf OK ({time.monotonic()-t1:.1f}s)", flush=True)
    except Exception as e:
        print(f"  TabFM err: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
