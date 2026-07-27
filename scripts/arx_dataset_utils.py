#!/usr/bin/env python3
"""Shared helpers for ARX raw and GR00T LeRobot dataset tooling."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import subprocess
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
DEFAULT_CONTRACT = WORKSPACE_ROOT / "configs" / "arx_r5" / "capture_contract.json"


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise ValueError(f"missing file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text().splitlines()
    except FileNotFoundError as exc:
        raise ValueError(f"missing file: {path}") from exc
    rows: list[dict[str, Any]] = []
    for line_number, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"expected an object at {path}:{line_number}")
        rows.append(row)
    if not rows:
        raise ValueError(f"empty JSONL file: {path}")
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_rate(value: str | int | float | None) -> float:
    if value in (None, "", "0/0"):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    return float(Fraction(value))


def probe_video(path: Path, *, count_frames: bool = True) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
    ]
    if count_frames:
        command.append("-count_frames")
    command.extend(
        [
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,nb_read_frames,duration",
            "-of",
            "json",
            str(path),
        ]
    )
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except FileNotFoundError as exc:
        raise ValueError("ffprobe is required but was not found in PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"ffprobe timed out for {path}") from exc
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() if exc.stderr else "unknown ffprobe error"
        raise ValueError(f"cannot probe video {path}: {detail}") from exc

    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected one video stream in {path}, found {len(streams)}")
    stream = streams[0]
    frame_text = stream.get("nb_read_frames") or stream.get("nb_frames")
    try:
        frames = int(frame_text) if frame_text not in (None, "N/A") else None
    except (TypeError, ValueError):
        frames = None
    fps = parse_rate(stream.get("avg_frame_rate") or stream.get("r_frame_rate"))
    return {
        "codec": stream.get("codec_name"),
        "width": int(stream.get("width", 0)),
        "height": int(stream.get("height", 0)),
        "pix_fmt": stream.get("pix_fmt"),
        "fps": fps,
        "frames": frames,
        "duration": float(stream.get("duration") or 0.0),
    }


def video_path(root: Path, info: dict[str, Any], episode_index: int, camera: str) -> Path:
    pattern = info.get("video_path")
    if not pattern:
        raise ValueError("meta/info.json has no video_path pattern")
    chunk_size = int(info.get("chunks_size", 1000))
    return root / pattern.format(
        episode_chunk=episode_index // chunk_size,
        video_key=f"observation.images.{camera}",
        episode_index=episode_index,
    )


def parquet_path(root: Path, info: dict[str, Any], episode_index: int) -> Path:
    pattern = info.get("data_path")
    if not pattern:
        raise ValueError("meta/info.json has no data_path pattern")
    chunk_size = int(info.get("chunks_size", 1000))
    return root / pattern.format(
        episode_chunk=episode_index // chunk_size,
        episode_index=episode_index,
    )
