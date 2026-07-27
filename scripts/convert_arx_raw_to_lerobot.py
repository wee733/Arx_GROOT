#!/usr/bin/env python3
"""Convert the portable ARX raw-v1 handoff into GR00T LeRobot v2.1.

Raw layout:

  RAW/dataset.json
  RAW/episodes/episode_000000/episode.json
  RAW/episodes/episode_000000/trajectory.npz
  RAW/episodes/episode_000000/front.mp4
  RAW/episodes/episode_000000/wrist.mp4

trajectory.npz must contain timestamp/front_timestamp/wrist_timestamp[T],
state[T,7], and action[T,7]. Camera timestamps are mandatory so synchronization
can be audited before conversion.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from arx_dataset_utils import DEFAULT_CONTRACT, load_json, probe_video, write_json, write_jsonl


CHUNK_SIZE = 1000


def fail(message: str) -> None:
    raise ValueError(message)


def require_equal(actual, expected, label: str) -> None:
    if actual != expected:
        fail(f"{label} must be {expected!r}, got {actual!r}")


def fixed_float_list(values: np.ndarray) -> pa.FixedSizeListArray:
    flat = pa.array(values.astype(np.float32, copy=False).reshape(-1), type=pa.float32())
    return pa.FixedSizeListArray.from_arrays(flat, list_size=7)


def inspect_raw_episode(
    episode_dir: Path,
    episode_index: int,
    dataset_meta: dict,
    contract: dict,
) -> dict:
    expected_name = f"episode_{episode_index:06d}"
    if episode_dir.name != expected_name:
        fail(f"raw episode directories must be contiguous; expected {expected_name}")
    episode_meta = load_json(episode_dir / "episode.json")
    require_equal(
        episode_meta.get("episode_index"),
        episode_index,
        f"{episode_dir}/episode.json episode_index",
    )
    task = episode_meta.get("task")
    if not isinstance(task, str) or not task.strip():
        fail(f"{episode_dir}/episode.json requires a non-empty task string")
    if episode_meta.get("success") is not True:
        fail(f"{episode_dir} is not marked success=true; failed demonstrations are excluded")

    trajectory_path = episode_dir / "trajectory.npz"
    try:
        with np.load(trajectory_path, allow_pickle=False) as payload:
            required = {
                "timestamp",
                "front_timestamp",
                "wrist_timestamp",
                "state",
                "action",
            }
            missing = required - set(payload.files)
            if missing:
                fail(f"{trajectory_path} is missing arrays: {sorted(missing)}")
            timestamp = np.asarray(payload["timestamp"], dtype=np.float64).copy()
            state = np.asarray(payload["state"], dtype=np.float32).copy()
            action = np.asarray(payload["action"], dtype=np.float32).copy()
            camera_timestamp_payload = {
                camera: np.asarray(payload[f"{camera}_timestamp"], dtype=np.float64).copy()
                for camera in contract["camera_keys"]
                if f"{camera}_timestamp" in payload.files
            }
    except FileNotFoundError as exc:
        raise ValueError(f"missing file: {trajectory_path}") from exc
    length = int(timestamp.shape[0]) if timestamp.ndim == 1 else -1
    if length < int(contract["action_horizon"]):
        fail(
            f"{episode_dir} has {length} frames; need at least "
            f"{contract['action_horizon']} for one action chunk"
        )
    if state.shape != (length, 7) or action.shape != (length, 7):
        fail(
            f"{trajectory_path} shapes must be timestamp[{length}], state/action[{length},7]; "
            f"got {timestamp.shape}, {state.shape}, {action.shape}"
        )
    require_equal(
        episode_meta.get("length"),
        length,
        f"{episode_dir}/episode.json length",
    )
    if not np.isfinite(timestamp).all() or not np.isfinite(state).all() or not np.isfinite(action).all():
        fail(f"{trajectory_path} contains NaN or Inf")
    deltas = np.diff(timestamp)
    if np.any(deltas <= 0):
        fail(f"{trajectory_path} timestamps must be strictly increasing")
    fps = float(dataset_meta["fps"])
    expected_dt = 1.0 / fps
    median_tolerance = expected_dt * float(contract["timestamp_median_tolerance_ratio"])
    max_tolerance = expected_dt * float(contract["timestamp_max_tolerance_ratio"])
    max_timestamp_error = 0.0
    if len(deltas):
        median_error = abs(float(np.median(deltas)) - expected_dt)
        max_timestamp_error = float(np.max(np.abs(deltas - expected_dt)))
        if median_error > median_tolerance:
            fail(
                f"{trajectory_path} median dt={np.median(deltas):.6f}s does not match "
                f"{fps:g} FPS"
            )
        if max_timestamp_error > max_tolerance:
            fail(
                f"{trajectory_path} timestamp gap/jitter={max_timestamp_error:.6f}s "
                f"exceeds {max_tolerance:.6f}s"
            )

    lower = np.asarray(contract["lower_limits"], dtype=np.float32)
    upper = np.asarray(contract["upper_limits"], dtype=np.float32)
    tolerance = float(contract["joint_limit_tolerance"])
    for label, values in (("state", state), ("action", action)):
        bad = np.argwhere((values < lower - tolerance) | (values > upper + tolerance))
        if bad.size:
            row, dim = bad[0].tolist()
            fail(
                f"{trajectory_path} {label}[{row},{dim}]={values[row, dim]:.6f} violates "
                f"{contract['joint_names'][dim]} limits [{lower[dim]}, {upper[dim]}]"
            )

    max_camera_skew = float(contract["camera_timestamp_max_skew_frames"]) / fps
    camera_master_skews: dict[str, float] = {}
    for camera in contract["camera_keys"]:
        if camera in camera_timestamp_payload:
            key = f"{camera}_timestamp"
            camera_ts = camera_timestamp_payload[camera]
            if camera_ts.shape != timestamp.shape or not np.isfinite(camera_ts).all():
                fail(f"{trajectory_path} {key} must be finite and shape {timestamp.shape}")
            if np.any(np.diff(camera_ts) <= 0):
                fail(f"{trajectory_path} {key} must be strictly increasing")
            skew = float(np.max(np.abs(camera_ts - timestamp)))
            if skew > max_camera_skew:
                fail(
                    f"{trajectory_path} {camera} max timestamp skew={skew:.6f}s exceeds "
                    f"half-frame tolerance {max_camera_skew:.6f}s"
                )
            camera_master_skews[camera] = skew
    camera_pair_skew: float | None = None
    if all(camera in camera_timestamp_payload for camera in contract["camera_keys"]):
        front_ts = camera_timestamp_payload[contract["camera_keys"][0]]
        wrist_ts = camera_timestamp_payload[contract["camera_keys"][1]]
        camera_pair_skew = float(np.max(np.abs(front_ts - wrist_ts)))
        if camera_pair_skew > max_camera_skew:
            fail(
                f"{trajectory_path} camera-pair max timestamp skew="
                f"{camera_pair_skew:.6f}s exceeds half-frame tolerance "
                f"{max_camera_skew:.6f}s"
            )

    videos: dict[str, dict] = {}
    for camera in contract["camera_keys"]:
        path = episode_dir / f"{camera}.mp4"
        if not path.is_file():
            fail(f"missing video: {path}")
        probe = probe_video(path, count_frames=True)
        if probe["frames"] != length:
            fail(f"{path} frames={probe['frames']} but trajectory rows={length}")
        if probe["width"] <= 0 or probe["height"] <= 0:
            fail(f"invalid video resolution for {path}")
        if probe["codec"] != contract["video_codec"]:
            fail(
                f"{path} codec={probe['codec']!r}; fixed ARX delivery codec is "
                f"{contract['video_codec']!r}"
            )
        if probe["pix_fmt"] != contract["video_pix_fmt"]:
            fail(
                f"{path} pixel format={probe['pix_fmt']!r}; expected "
                f"{contract['video_pix_fmt']!r}"
            )
        if not math.isclose(
            probe["fps"],
            fps,
            rel_tol=0.0,
            abs_tol=float(contract["video_fps_tolerance"]),
        ):
            fail(f"{path} fps={probe['fps']} does not match dataset fps={fps}")
        expected_duration = length / fps
        if probe["duration"] > 0 and abs(probe["duration"] - expected_duration) > expected_dt:
            fail(
                f"{path} duration={probe['duration']:.6f}s is inconsistent with "
                f"{length} frames at {fps:g} FPS"
            )
        videos[camera] = {"path": path, **probe}

    source_timestamp_origin = float(
        episode_meta.get("source_timestamp_origin", timestamp[0])
    )
    if not math.isfinite(source_timestamp_origin):
        fail(f"{episode_dir}/episode.json source_timestamp_origin must be finite")

    return {
        "task": task.strip(),
        "episode_meta": episode_meta,
        "timestamp": timestamp,
        "state": state,
        "action": action,
        "length": length,
        "videos": videos,
        "source_timestamp_origin": source_timestamp_origin,
        "max_timestamp_error": max_timestamp_error,
        "camera_master_skews": camera_master_skews,
        "camera_pair_skew": camera_pair_skew,
    }


def make_video_feature(probe: dict, fps: float) -> dict:
    return {
        "dtype": "video",
        "shape": [probe["height"], probe["width"], 3],
        "names": ["height", "width", "channels"],
        "info": {
            "video.height": probe["height"],
            "video.width": probe["width"],
            "video.codec": probe["codec"],
            "video.pix_fmt": probe["pix_fmt"],
            "video.is_depth_map": False,
            "video.fps": fps,
            "video.channels": 3,
            "has_audio": False,
        },
    }


def convert(raw_root: Path, output_root: Path, contract_path: Path) -> None:
    if output_root.exists():
        fail(f"output already exists; refusing to overwrite: {output_root}")
    raw_meta = load_json(raw_root / "dataset.json")
    contract = load_json(contract_path)
    require_equal(raw_meta.get("schema_version"), "arx-raw-v1", "schema_version")
    require_equal(raw_meta.get("robot_type"), contract["robot_type"], "robot_type")
    require_equal(raw_meta.get("fps"), contract["fps"], "fps")
    require_equal(raw_meta.get("joint_names"), contract["joint_names"], "joint_names")
    require_equal(raw_meta.get("state_units"), contract["units"], "state_units")
    require_equal(raw_meta.get("action_units"), contract["units"], "action_units")
    require_equal(
        raw_meta.get("action_semantics"),
        "absolute_command_target",
        "action_semantics",
    )
    require_equal(raw_meta.get("camera_color_order"), "RGB", "camera_color_order")
    require_equal(raw_meta.get("camera_keys"), contract["camera_keys"], "camera_keys")
    require_equal(raw_meta.get("video_codec"), contract["video_codec"], "video_codec")
    require_equal(raw_meta.get("video_pix_fmt"), contract["video_pix_fmt"], "video_pix_fmt")
    if not isinstance(raw_meta.get("video_encoder"), str) or not raw_meta["video_encoder"]:
        fail("video_encoder must identify the H.264 encoder used during capture")
    if raw_meta.get("action_source") not in contract["allowed_action_sources"]:
        fail(
            f"action_source must be one of {contract['allowed_action_sources']}, "
            f"got {raw_meta.get('action_source')!r}"
        )

    episode_dirs = sorted((raw_root / "episodes").glob("episode_*"))
    if not episode_dirs:
        fail(f"no episodes found under {raw_root / 'episodes'}")
    inspected = [
        inspect_raw_episode(path, index, raw_meta, contract)
        for index, path in enumerate(episode_dirs)
    ]

    for camera in contract["camera_keys"]:
        first = inspected[0]["videos"][camera]
        signature = (first["width"], first["height"], first["codec"], first["pix_fmt"])
        for episode_index, episode in enumerate(inspected[1:], 1):
            probe = episode["videos"][camera]
            current = (probe["width"], probe["height"], probe["codec"], probe["pix_fmt"])
            if current != signature:
                fail(
                    f"camera {camera} encoding changes at episode {episode_index}: "
                    f"expected {signature}, got {current}"
                )

    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.staging-", dir=output_root.parent)
    )
    try:
        task_to_index: dict[str, int] = {}
        tasks: list[dict] = []
        episodes_meta: list[dict] = []
        global_index = 0
        fps = float(raw_meta["fps"])

        for episode_index, episode in enumerate(inspected):
            task = episode["task"]
            if task not in task_to_index:
                task_to_index[task] = len(task_to_index)
                tasks.append({"task_index": task_to_index[task], "task": task})
            task_index = task_to_index[task]
            length = episode["length"]
            indices = np.arange(global_index, global_index + length, dtype=np.int64)
            frame_indices = np.arange(length, dtype=np.int64)
            table = pa.Table.from_arrays(
                [
                    fixed_float_list(episode["state"]),
                    fixed_float_list(episode["action"]),
                    pa.array((frame_indices / fps).astype(np.float32), type=pa.float32()),
                    pa.array(frame_indices, type=pa.int64()),
                    pa.array(np.full(length, episode_index, dtype=np.int64), type=pa.int64()),
                    pa.array(indices, type=pa.int64()),
                    pa.array(np.full(length, task_index, dtype=np.int64), type=pa.int64()),
                    pa.array(np.full(length, task_index, dtype=np.int64), type=pa.int64()),
                    pa.array(np.zeros(length, dtype=np.float32), type=pa.float32()),
                    pa.array(frame_indices == length - 1, type=pa.bool_()),
                ],
                names=[
                    "observation.state",
                    "action",
                    "timestamp",
                    "frame_index",
                    "episode_index",
                    "index",
                    "task_index",
                    "annotation.human.task_description",
                    "next.reward",
                    "next.done",
                ],
            )
            chunk = episode_index // CHUNK_SIZE
            parquet_dest = (
                staging / "data" / f"chunk-{chunk:03d}" / f"episode_{episode_index:06d}.parquet"
            )
            parquet_dest.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, parquet_dest, compression="zstd")

            for camera in contract["camera_keys"]:
                video_dest = (
                    staging
                    / "videos"
                    / f"chunk-{chunk:03d}"
                    / f"observation.images.{camera}"
                    / f"episode_{episode_index:06d}.mp4"
                )
                video_dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(episode["videos"][camera]["path"], video_dest)

            episodes_meta.append(
                {"episode_index": episode_index, "tasks": [task], "length": length}
            )
            global_index += length

        first_videos = inspected[0]["videos"]
        vector_names = [f"joint{i}" for i in range(1, 7)] + ["gripper"]
        scalar_feature = {"dtype": "int64", "shape": [1], "names": None}
        info = {
            "codebase_version": "v2.1",
            "robot_type": contract["robot_type"],
            "total_episodes": len(inspected),
            "total_frames": global_index,
            "total_tasks": len(tasks),
            "chunks_size": CHUNK_SIZE,
            "fps": fps,
            "splits": {"train": f"0:{len(inspected)}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": {
                "action": {"dtype": "float32", "names": vector_names, "shape": [7]},
                "observation.state": {
                    "dtype": "float32",
                    "names": vector_names,
                    "shape": [7],
                },
                "observation.images.front": make_video_feature(first_videos["front"], fps),
                "observation.images.wrist": make_video_feature(first_videos["wrist"], fps),
                "timestamp": {"dtype": "float32", "shape": [1], "names": None},
                "frame_index": scalar_feature,
                "episode_index": scalar_feature,
                "index": scalar_feature,
                "task_index": scalar_feature,
                "annotation.human.task_description": scalar_feature,
                "next.reward": {"dtype": "float32", "shape": [1], "names": None},
                "next.done": {"dtype": "bool", "shape": [1], "names": None},
            },
            "total_chunks": math.ceil(len(inspected) / CHUNK_SIZE),
            "total_videos": len(inspected) * len(contract["camera_keys"]),
        }
        write_json(staging / "meta" / "info.json", info)
        write_jsonl(staging / "meta" / "tasks.jsonl", tasks)
        write_jsonl(staging / "meta" / "episodes.jsonl", episodes_meta)
        shutil.copy2(
            Path(__file__).resolve().parents[1] / "configs" / "arx_r5" / "modality.json",
            staging / "meta" / "modality.json",
        )
        capture_manifest = {
            "schema_version": contract["schema_version"],
            "source_format": "arx-raw-v1",
            "source_dataset": str(raw_root),
            "fps": fps,
            "joint_names": contract["joint_names"],
            "state_units": contract["units"],
            "action_units": contract["units"],
            "action_source": raw_meta["action_source"],
            "action_semantics": raw_meta["action_semantics"],
            "camera_color_order": raw_meta["camera_color_order"],
            "camera_keys": contract["camera_keys"],
            "video_codec": contract["video_codec"],
            "video_encoder": raw_meta["video_encoder"],
            "video_pix_fmt": contract["video_pix_fmt"],
            "timestamp_policy": "canonical_frame_index_over_fps",
            "source_timestamp_start_seconds": {
                "min": min(episode["source_timestamp_origin"] for episode in inspected),
                "max": max(episode["source_timestamp_origin"] for episode in inspected),
            },
            "max_source_timestamp_jitter_seconds": max(
                episode["max_timestamp_error"] for episode in inspected
            ),
            "camera_timestamp_episode_counts": {
                camera: sum(
                    camera in episode["camera_master_skews"] for episode in inspected
                )
                for camera in contract["camera_keys"]
            },
            "max_camera_master_skew_seconds": (
                max(
                    skew
                    for episode in inspected
                    for skew in episode["camera_master_skews"].values()
                )
                if any(episode["camera_master_skews"] for episode in inspected)
                else None
            ),
            "max_camera_pair_skew_seconds": (
                max(
                    episode["camera_pair_skew"]
                    for episode in inspected
                    if episode["camera_pair_skew"] is not None
                )
                if any(episode["camera_pair_skew"] is not None for episode in inspected)
                else None
            ),
            "total_episodes": len(inspected),
            "total_frames": global_index,
        }
        write_json(staging / "meta" / "arx_capture.json", capture_manifest)
        os.replace(staging, output_root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    print(f"[PASS] converted ARX raw-v1 -> GR00T LeRobot v2.1: {output_root}")
    print(f"       episodes={len(inspected)}, frames={sum(ep['length'] for ep in inspected)}")
    print("       next: make prepare-arx DATASET=... (runtime validation + fresh stats)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        convert(
            args.raw_root.expanduser().resolve(),
            args.output_root.expanduser().resolve(),
            args.contract.expanduser().resolve(),
        )
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
