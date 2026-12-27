"""Download, verify SHA-256, and unpack ChEMBL-37 SQLite (`data/external/chembl/chembl_37.db`)."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

import ipaddress
import json
import socket
import threading
import urllib.parse
import urllib.request

_ORIG_GETADDRINFO = socket.getaddrinfo
_DNS_CACHE: dict[str, list[str]] = {}
_DNS_LOCK = threading.Lock()


def _doh_resolve_v4(host: str) -> list[str]:
    with _DNS_LOCK:
        if host in _DNS_CACHE:
            return _DNS_CACHE[host]
    url = f"https://1.1.1.1/dns-query?name={urllib.parse.quote(host)}&type=A"
    req = urllib.request.Request(url, headers={"Accept": "application/dns-json"})
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    ips = [a["data"] for a in payload.get("Answer", []) if a.get("type") == 1]
    if not ips:
        raise socket.gaierror(socket.EAI_NONAME, f"No A record for {host}")
    with _DNS_LOCK:
        _DNS_CACHE[host] = ips
    return ips


def _resilient_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if isinstance(host, str) and host not in ("localhost", "0.0.0.0", "127.0.0.1"):
        try:
            ipaddress.ip_address(host)
        except ValueError:
            if family in (0, socket.AF_INET):
                try:
                    ips = _doh_resolve_v4(host)
                    return [
                        res
                        for ip in ips
                        for res in _ORIG_GETADDRINFO(ip, port, socket.AF_INET, type, proto, flags)
                    ]
                except Exception:
                    pass
    return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)


socket.getaddrinfo = _resilient_getaddrinfo

CHEMBL_DIR = Path(__file__).resolve().parents[2] / "data" / "external" / "chembl"
CHECKSUMS_URL = "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/checksums.txt"
EBI_TAR_URL = "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37_sqlite.tar.gz"
MIRROR_TAR_URL = "https://huggingface.co/datasets/hyosoon0/kfold-affinity-labels/resolve/main/chembl/chembl_37_sqlite.tar.gz"
EXPECTED_SIZE = 5_764_252_857
CHUNK_SIZE = 16 * 1024 * 1024  # 16 MiB

CHECKSUMS_PATH = CHEMBL_DIR / "checksums.txt"
TAR_PATH = CHEMBL_DIR / "chembl_37_sqlite.tar.gz"
DB_PATH = CHEMBL_DIR / "chembl_37.db"
PARTS_DIR = CHEMBL_DIR / ".dl_parts"


def _ipv4_client(timeout_read: float = 90.0) -> httpx.Client:
    return httpx.Client(
        transport=httpx.HTTPTransport(local_address="0.0.0.0", retries=2),
        follow_redirects=True,
        timeout=httpx.Timeout(20.0, read=timeout_read),
    )


def fetch_checksums() -> str:
    CHEMBL_DIR.mkdir(parents=True, exist_ok=True)
    with _ipv4_client(timeout_read=30.0) as client:
        r = client.get(CHECKSUMS_URL)
        r.raise_for_status()
        CHECKSUMS_PATH.write_text(r.text, encoding="utf-8")
    return parse_expected_sha256()


def parse_expected_sha256() -> str:
    if not CHECKSUMS_PATH.exists():
        return fetch_checksums()
    for line in CHECKSUMS_PATH.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1].endswith("chembl_37_sqlite.tar.gz"):
            sha = parts[0].lower()
            print(f"[checksums] Official EBI SHA-256 for chembl_37_sqlite.tar.gz: {sha}", flush=True)
            return sha
    raise RuntimeError(f"chembl_37_sqlite.tar.gz not found in {CHECKSUMS_PATH}")


def _probe_speed(url: str, n_bytes: int = 2 * 1024 * 1024) -> float:
    t0 = time.monotonic()
    try:
        with _ipv4_client(timeout_read=15.0) as client:
            with client.stream("GET", url, headers={"Range": f"bytes=0-{n_bytes - 1}"}) as r:
                r.raise_for_status()
                got = sum(len(b) for b in r.iter_bytes(65536))
        dt = max(time.monotonic() - t0, 1e-3)
        return (got / 1e6) / dt
    except Exception as e:
        print(f"[probe] {url} failed: {e}", flush=True)
        return 0.0


def _choose_urls() -> list[str]:
    s_ebi = _probe_speed(EBI_TAR_URL)
    print(f"[probe] Official EBI single-stream probe: {s_ebi:.2f} MB/s", flush=True)
    if s_ebi >= 5.0:
        return [EBI_TAR_URL, MIRROR_TAR_URL]
    s_mir = _probe_speed(MIRROR_TAR_URL)
    print(f"[probe] CDN mirror single-stream probe:   {s_mir:.2f} MB/s", flush=True)
    if s_mir > s_ebi * 1.5 and s_mir > 0.1:
        print("[probe] Using CDN mirror as primary (verified against official EBI SHA-256)", flush=True)
        return [MIRROR_TAR_URL, EBI_TAR_URL]
    return [EBI_TAR_URL, MIRROR_TAR_URL]


def verify_sha256(path: Path, expected_sha: str) -> None:
    print(f"[verify] Computing SHA-256 of {path} ({path.stat().st_size:,} bytes)...", flush=True)
    t0 = time.monotonic()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while buf := f.read(8 * 1024 * 1024):
            h.update(buf)
    got = h.hexdigest().lower()
    print(f"[verify] SHA-256 = {got} ({time.monotonic() - t0:.1f}s)", flush=True)
    if got != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch! Expected {expected_sha}, got {got}")
    print("[verify] Checksum OK!", flush=True)


def download_archive(workers: int = 16) -> None:
    if DB_PATH.exists() and DB_PATH.stat().st_size > 10_000_000_000:
        print(f"[skip] {DB_PATH} already unpacked ({DB_PATH.stat().st_size / 1e9:.2f} GB)", flush=True)
        return

    expected_sha = parse_expected_sha256()
    CHEMBL_DIR.mkdir(parents=True, exist_ok=True)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)

    n_chunks = (EXPECTED_SIZE + CHUNK_SIZE - 1) // CHUNK_SIZE
    if TAR_PATH.exists() and TAR_PATH.stat().st_size == EXPECTED_SIZE and len(list(PARTS_DIR.glob("*.done"))) == n_chunks:
        verify_sha256(TAR_PATH, expected_sha)
        return

    if not TAR_PATH.exists() or TAR_PATH.stat().st_size != EXPECTED_SIZE:
        for p in PARTS_DIR.glob("*.done"):
            p.unlink()
        with open(TAR_PATH, "wb") as f:
            f.truncate(EXPECTED_SIZE)

    urls = _choose_urls()
    todo = []
    done_bytes = 0
    for idx in range(n_chunks):
        start = idx * CHUNK_SIZE
        end = min(EXPECTED_SIZE - 1, start + CHUNK_SIZE - 1)
        marker = PARTS_DIR / f"{idx:05d}.done"
        if marker.exists():
            done_bytes += end - start + 1
        else:
            todo.append((idx, start, end, marker))

    print(
        f"[download] {done_bytes / 1e6:.1f} / {EXPECTED_SIZE / 1e6:.1f} MB done "
        f"({len(todo)}/{n_chunks} chunks remaining, workers={workers})",
        flush=True,
    )

    if todo:
        fd = os.open(TAR_PATH, os.O_RDWR)
        t0 = time.monotonic()
        start_done = done_bytes

        def fetch_one(task: tuple[int, int, int, Path]) -> int:
            idx, start, end, marker = task
            need = end - start + 1
            for attempt in range(12):
                url = urls[0] if attempt % 3 != 2 else urls[min(1, len(urls) - 1)]
                try:
                    with _ipv4_client(timeout_read=90.0) as client:
                        with client.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as resp:
                            if resp.status_code not in (200, 206):
                                raise RuntimeError(f"HTTP {resp.status_code}")
                            pos = start
                            got = 0
                            for buf in resp.iter_bytes(262144):
                                os.pwrite(fd, buf, pos)
                                pos += len(buf)
                                got += len(buf)
                            if got != need:
                                raise RuntimeError(f"Short read {got} != {need}")
                    marker.touch()
                    return need
                except Exception as e:
                    if attempt == 11:
                        raise RuntimeError(f"Chunk {idx} failed after 12 attempts: {e}") from e
                    time.sleep(min(2.0 * (attempt + 1), 15.0))
            return 0

        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(fetch_one, t) for t in todo]
                last_log = t0
                for fut in as_completed(futs):
                    done_bytes += fut.result()
                    now = time.monotonic()
                    if now - last_log >= 5.0 or done_bytes == EXPECTED_SIZE:
                        dt = max(now - t0, 1e-3)
                        bps = (done_bytes - start_done) / dt
                        eta_m = (EXPECTED_SIZE - done_bytes) / max(bps, 1.0) / 60.0
                        print(
                            f"  {100.0 * done_bytes / EXPECTED_SIZE:5.1f}% | "
                            f"{done_bytes / 1e6:7.1f} / {EXPECTED_SIZE / 1e6:.1f} MB | "
                            f"{bps / 1e6:6.2f} MB/s | ETA {eta_m:5.1f} min",
                            flush=True,
                        )
                        last_log = now
        finally:
            os.close(fd)

    verify_sha256(TAR_PATH, expected_sha)


def unpack_and_cleanup() -> None:
    if DB_PATH.exists() and DB_PATH.stat().st_size > 10_000_000_000:
        print(f"[skip] {DB_PATH} already unpacked ({DB_PATH.stat().st_size / 1e9:.2f} GB)", flush=True)
    else:
        assert TAR_PATH.exists(), f"Missing {TAR_PATH}"
        expected_sha = parse_expected_sha256()
        verify_sha256(TAR_PATH, expected_sha)
        print(f"[unpack] Extracting {TAR_PATH.name} via pigz + tar...", flush=True)
        t0 = time.monotonic()
        pigz = shutil.which("pigz")
        if pigz:
            cmd = f"{pigz} -dc {TAR_PATH} | tar -xf - -C {CHEMBL_DIR}"
            subprocess.run(["bash", "-c", cmd], check=True)
        else:
            subprocess.run(["tar", "-xzf", str(TAR_PATH), "-C", str(CHEMBL_DIR)], check=True)

        found = [p for p in CHEMBL_DIR.rglob("chembl_37.db") if p != DB_PATH]
        if not found and not DB_PATH.exists():
            raise RuntimeError(f"chembl_37.db not found under {CHEMBL_DIR} after extraction")
        if found:
            found[0].replace(DB_PATH)
        sub_dir = CHEMBL_DIR / "chembl_37"
        if sub_dir.is_dir():
            shutil.rmtree(sub_dir)
        print(f"[unpack] Ready: {DB_PATH} ({DB_PATH.stat().st_size / 1e9:.2f} GB, {time.monotonic() - t0:.1f}s)", flush=True)

    # Sanity query on unpacked SQLite DB
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    ver = con.execute("SELECT name, creation_date FROM version").fetchall()
    coadd_n = con.execute("SELECT COUNT(*) FROM assays WHERE src_id = 40").fetchone()[0]
    con.close()
    print(f"[sqlite] Verified ChEMBL version={ver}, CO-ADD (src_id=40) assays={coadd_n}", flush=True)

    if TAR_PATH.exists():
        TAR_PATH.unlink()
        print(f"[cleanup] Deleted archive {TAR_PATH.name}", flush=True)
    if PARTS_DIR.exists():
        shutil.rmtree(PARTS_DIR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=("checksums", "download", "unpack", "all"), default="all")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    if args.step in ("checksums", "all"):
        fetch_checksums()
    if args.step in ("download", "all"):
        download_archive(workers=args.workers)
    if args.step in ("unpack", "all"):
        unpack_and_cleanup()


if __name__ == "__main__":
    main()
