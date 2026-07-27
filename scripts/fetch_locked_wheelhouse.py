#!/usr/bin/env python3
"""Fetch the large locked x86_64 wheels through a PyPI transport mirror.

The wheel selection and SHA-256 values always come from the pinned uv.lock. The
mirror changes transport only; every completed file is verified against the
official lock before it is accepted.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import sys
import tomllib
from urllib.parse import urlparse
from urllib.request import Request, urlopen


PACKAGES = {
    "numpy": "1.26.4",
    "pandas": "2.2.3",
    "nvidia-cublas-cu12": "12.8.4.1",
    "nvidia-cuda-nvrtc-cu12": "12.8.93",
    "nvidia-cudnn-cu12": "9.10.2.21",
    "nvidia-cufft-cu12": "11.3.3.83",
    "nvidia-curand-cu12": "10.3.9.90",
    "nvidia-cusolver-cu12": "11.7.3.90",
    "nvidia-cusparse-cu12": "12.5.8.93",
    "nvidia-cusparselt-cu12": "0.7.1",
    "nvidia-nccl-cu12": "2.27.5",
    "nvidia-nvjitlink-cu12": "12.8.93",
    "nvidia-nvshmem-cu12": "3.3.20",
    "opencv-python-headless": "4.11.0.86",
    "pyarrow": "23.0.1",
    "scipy": "1.15.3",
    "triton": "3.5.0",
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def choose_wheels(lock_path: Path) -> list[dict[str, str]]:
    lock = tomllib.loads(lock_path.read_text())
    candidates_by_name: dict[str, list[dict[str, str]]] = {name: [] for name in PACKAGES}
    for package in lock["package"]:
        name = package["name"]
        if name not in PACKAGES or str(package["version"]) != PACKAGES[name]:
            continue
        for wheel in package.get("wheels", []):
            url = wheel.get("url", "")
            filename = Path(urlparse(url).path).name
            if not filename.endswith(".whl") or "x86_64" not in filename:
                continue
            if "manylinux" not in filename or "musllinux" in filename:
                continue
            if "cp312" not in filename and "py3-none" not in filename and "abi3" not in filename:
                continue
            candidates_by_name[name].append(wheel)
    selected: list[dict[str, str]] = []
    for name, candidates in candidates_by_name.items():
        if len(candidates) != 1:
            raise ValueError(f"expected one x86_64 wheel for {name}, found {len(candidates)}")
        wheel = candidates[0]
        selected.append(
            {
                "package": name,
                "url": wheel["url"],
                "hash": wheel["hash"].removeprefix("sha256:"),
                "filename": Path(urlparse(wheel["url"]).path).name,
            }
        )
    return sorted(selected, key=lambda item: item["package"])


def transport_url(official_url: str, mirror_base: str) -> str:
    parsed = urlparse(official_url)
    if parsed.netloc == "files.pythonhosted.org":
        return mirror_base.rstrip("/") + parsed.path
    return official_url


def fetch(item: dict[str, str], output: Path, mirror_base: str) -> str:
    destination = output / item["filename"]
    if destination.exists() and digest(destination) == item["hash"]:
        return f"[PASS] cached {item['package']}: {destination.name}"
    partial = destination.with_suffix(destination.suffix + ".partial")
    partial.unlink(missing_ok=True)
    url = transport_url(item["url"], mirror_base)
    request = Request(url, headers={"User-Agent": "Arx-GROOT-wheelhouse/1.0"})
    try:
        with urlopen(request, timeout=600) as response, partial.open("wb") as stream:
            while chunk := response.read(4 * 1024 * 1024):
                stream.write(chunk)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    actual = digest(partial)
    if actual != item["hash"]:
        partial.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for {item['package']}: got {actual}, expected {item['hash']}"
        )
    os.replace(partial, destination)
    return f"[PASS] downloaded {item['package']}: {destination.name}"


def verify(item: dict[str, str], output: Path) -> str:
    destination = output / item["filename"]
    if not destination.is_file():
        raise ValueError(f"missing locked wheel for {item['package']}: {destination}")
    actual = digest(destination)
    if actual != item["hash"]:
        raise ValueError(
            f"SHA-256 mismatch for {item['package']}: got {actual}, expected {item['hash']}"
        )
    return f"[PASS] verified {item['package']}: {destination.name}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--mirror-base",
        default="https://mirrors.aliyun.com/pypi",
        help="Transport mirror prefix replacing files.pythonhosted.org.",
    )
    parser.add_argument("--workers", type=int, default=6)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--verify-only",
        action="store_true",
        help="Require every selected wheel to exist and match uv.lock without downloading.",
    )
    action.add_argument(
        "--print-packages",
        action="store_true",
        help="Print the selected normalized package names, one per line.",
    )
    action.add_argument(
        "--print-paths",
        action="store_true",
        help="Print the selected wheel paths, one per line.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        wheels = choose_wheels(args.lock.expanduser().resolve())
        output = args.output.expanduser().resolve()
        if args.print_packages:
            for item in wheels:
                print(item["package"])
            return 0
        if args.print_paths:
            for item in wheels:
                print(output / item["filename"])
            return 0
        if args.verify_only:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = {executor.submit(verify, item, output): item for item in wheels}
                for future in as_completed(futures):
                    print(future.result(), flush=True)
            print(f"[PASS] verified wheelhouse: {output}")
            return 0
        output.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(fetch, item, output, args.mirror_base): item
                for item in wheels
            }
            for future in as_completed(futures):
                print(future.result(), flush=True)
        print(f"[PASS] verified wheelhouse: {output}")
    except (OSError, ValueError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
