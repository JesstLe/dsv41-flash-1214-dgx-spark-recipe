#!/usr/bin/env python3
"""
Fast, resumable, SHA256-verified 8-stream ModelScope downloader for
DeepSeek-V4.1-Flash-1214 external Engram shards (47 & 48, ~203 GB total).

Populates the exact Hugging Face hub cache layout (`blobs/<sha256>` +
`snapshots/<rev>/model-0004{7,8}-of-00048.safetensors` symlinks) so
MiaAI-Lab's `./scripts/prepare.sh` immediately recognizes both shards as
cached and skips straight to per-rank Engram packing.
"""
import concurrent.futures
import hashlib
import os
import subprocess
import time
from pathlib import Path

REV = os.environ.get("ENGRAM_REVISION", "1589ebaad349c28fa53ee02584ff0b48c1728522")
HF_CACHE = Path(os.path.expanduser(os.environ.get("HF_CACHE", "~/.cache/dsv41-hf")))
HUB_DIR = HF_CACHE / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash-1214"
BLOBS = HUB_DIR / "blobs"
SNAP = HUB_DIR / "snapshots" / REV
CHUNK_SIZE = int(os.environ.get("CHUNK_MIB", "128")) * 1024 * 1024
WORKERS = int(os.environ.get("DL_WORKERS", "8"))

FILES = [
    (
        "model-00047-of-00048.safetensors",
        101535150936,
        "d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf",
        "https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/master/model-00047-of-00048.safetensors",
    ),
    (
        "model-00048-of-00048.safetensors",
        101537926640,
        "56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead",
        "https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/master/model-00048-of-00048.safetensors",
    ),
]


def download_file(name: str, total_size: int, sha256: str, url: str) -> None:
    BLOBS.mkdir(parents=True, exist_ok=True)
    SNAP.mkdir(parents=True, exist_ok=True)
    blob_path = BLOBS / sha256
    link_path = SNAP / name

    if blob_path.exists() and blob_path.stat().st_size == total_size:
        print(f"[{time.strftime('%F %T')}] {name} blob already complete ({total_size} bytes)", flush=True)
        if not link_path.exists():
            link_path.symlink_to(f"../../blobs/{sha256}")
        return

    part_path = BLOBS / f"{sha256}.ms.part"
    done_path = BLOBS / f"{sha256}.ms.done"

    done_chunks: set[int] = set()
    if done_path.exists() and part_path.exists():
        for line in done_path.read_text().splitlines():
            line = line.strip()
            if line.isdigit():
                done_chunks.add(int(line))

    fd = os.open(str(part_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        os.ftruncate(fd, total_size)
        num_chunks = (total_size + CHUNK_SIZE - 1) // CHUNK_SIZE
        todo = [i for i in range(num_chunks) if i not in done_chunks]

        bytes_done = sum(min(CHUNK_SIZE, total_size - i * CHUNK_SIZE) for i in done_chunks)
        import threading
        lock = threading.Lock()
        t0 = time.monotonic()
        start_bytes = bytes_done
        last_log = [t0]

        print(
            f"[{time.strftime('%F %T')}] Downloading {name} ({total_size/1e9:.2f} GB) "
            f"from ModelScope ({len(done_chunks)}/{num_chunks} chunks done, {WORKERS} workers)",
            flush=True,
        )

        def fetch_chunk(idx: int) -> None:
            nonlocal bytes_done
            start = idx * CHUNK_SIZE
            end = min(total_size - 1, start + CHUNK_SIZE - 1)
            expected = end - start + 1

            for attempt in range(1, 9):
                proc = subprocess.Popen(
                    [
                        "curl", "-fsSL",
                        "--connect-timeout", "15",
                        "--speed-time", "25",
                        "--speed-limit", "50000",
                        "--max-time", "300",
                        "-r", f"{start}-{end}",
                        url,
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                pos = start
                got = 0
                try:
                    assert proc.stdout is not None
                    while True:
                        buf = proc.stdout.read(1024 * 1024)
                        if not buf:
                            break
                        os.pwrite(fd, buf, pos)
                        n = len(buf)
                        pos += n
                        got += n
                        with lock:
                            bytes_done += n
                            now = time.monotonic()
                            if now - last_log[0] >= 10.0:
                                elapsed = max(now - t0, 0.1)
                                speed = (bytes_done - start_bytes) / elapsed / 1e6
                                rem = (total_size - bytes_done) / max(speed * 1e6, 1.0)
                                print(
                                    f"[{time.strftime('%F %T')}] {name}: "
                                    f"{bytes_done/1e9:.2f}/{total_size/1e9:.2f} GB "
                                    f"({bytes_done*100/total_size:.1f}%) | "
                                    f"{speed:.1f} MB/s | ETA {rem/60:.1f}m",
                                    flush=True,
                                )
                                last_log[0] = now
                    rc = proc.wait()
                    if rc == 0 and got == expected:
                        with lock:
                            with open(done_path, "a") as df:
                                df.write(f"{idx}\n")
                        return
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()

                with lock:
                    bytes_done -= got
                err = proc.stderr.read().decode(errors="ignore").strip() if proc.stderr else ""
                print(
                    f"[{time.strftime('%F %T')}] {name} chunk {idx} attempt {attempt} failed "
                    f"(got {got}/{expected}, rc={proc.returncode}): {err[:120]}",
                    flush=True,
                )
                time.sleep(min(attempt * 3, 15))
            raise RuntimeError(f"Failed chunk {idx} of {name} after retries")

        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(fetch_chunk, i) for i in todo]
            for f in concurrent.futures.as_completed(futs):
                f.result()
    finally:
        os.close(fd)

    print(f"[{time.strftime('%F %T')}] Verifying SHA256 for {name}...", flush=True)
    h = hashlib.sha256()
    with open(part_path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    got_sha = h.hexdigest()
    if got_sha != sha256:
        raise RuntimeError(f"SHA256 mismatch for {name}: expected {sha256}, got {got_sha}")

    os.replace(part_path, blob_path)
    done_path.unlink(missing_ok=True)
    if link_path.is_symlink() or link_path.exists():
        link_path.unlink()
    link_path.symlink_to(f"../../blobs/{sha256}")
    print(f"[{time.strftime('%F %T')}] Verified & installed {name} -> blobs/{sha256}", flush=True)


if __name__ == "__main__":
    for item in FILES:
        download_file(*item)
    print(f"[{time.strftime('%F %T')}] All Engram shards downloaded & verified from ModelScope!", flush=True)
