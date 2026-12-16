import subprocess
import time

import psutil


def get_resources() -> dict[str, float]:
    mem = psutil.virtual_memory()
    info: dict[str, float] = {
        "cpu_pct": psutil.cpu_percent(interval=0.2),
        "ram_pct": mem.percent,
        "ram_avail_gb": mem.available / 1e9,
        "gpu_vram_used_gb": 0.0,
        "gpu_vram_total_gb": 0.0,
        "gpu_vram_pct": 0.0,
        "gpu_util_pct": 0.0,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        used_mb, total_mb, util = [float(x.strip()) for x in out.splitlines()[0].split(",")]
        info["gpu_vram_used_gb"] = used_mb / 1024.0
        info["gpu_vram_total_gb"] = total_mb / 1024.0
        info["gpu_vram_pct"] = 100.0 * used_mb / total_mb
        info["gpu_util_pct"] = util
    except (OSError, subprocess.SubprocessError, ValueError):
        info["gpu_util_pct"] = 0.0
    return info


def wait_for_resources(
    max_ram_pct: float = 80.0,
    max_vram_pct: float = 80.0,
    need_gpu: bool = False,
    poll_s: float = 5.0,
    timeout_s: float = 600.0,
) -> dict[str, float]:
    t0 = time.monotonic()
    while True:
        r = get_resources()
        ram_ok = r["ram_pct"] <= max_ram_pct
        vram_ok = (not need_gpu) or (r["gpu_vram_pct"] <= max_vram_pct)
        if ram_ok and vram_ok:
            return r
        if time.monotonic() - t0 > timeout_s:
            return r
        time.sleep(poll_s)


if __name__ == "__main__":
    r = get_resources()
    print(
        f"CPU={r['cpu_pct']:.1f}% | RAM={r['ram_pct']:.1f}% ({r['ram_avail_gb']:.1f}GB free) | "
        f"GPU VRAM={r['gpu_vram_used_gb']:.2f}/{r['gpu_vram_total_gb']:.1f}GB ({r['gpu_vram_pct']:.1f}%) "
        f"Util={r['gpu_util_pct']:.0f}%"
    )
