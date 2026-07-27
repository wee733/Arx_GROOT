#!/usr/bin/env python3
"""Deep validation for ARX GR00T LeRobot-v2 datasets.

Unlike validate_arx_dataset.py, this tool reads every parquet row, probes every
video, and optionally decodes representative frames through GR00T's real video
loader. It is intended as the final gate immediately before statistics and
fine-tuning.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from arx_dataset_utils import (
    DEFAULT_CONTRACT,
    load_json,
    load_jsonl,
    parquet_path,
    probe_video,
    video_path,
)
from validate_arx_dataset import validate as validate_metadata


REQUIRED_COLUMNS = {
    "observation.state",
    "action",
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
    "annotation.human.task_description",
}

EXPECTED_COLUMN_TYPES = {
    "observation.state": pa.list_(pa.float32(), 7),
    "action": pa.list_(pa.float32(), 7),
    "timestamp": pa.float32(),
    "frame_index": pa.int64(),
    "episode_index": pa.int64(),
    "index": pa.int64(),
    "task_index": pa.int64(),
    "annotation.human.task_description": pa.int64(),
}


def fail(message: str) -> None:
    raise ValueError(message)


def as_matrix(table, column: str, expected_rows: int) -> np.ndarray:
    try:
        values = table.column(column).to_pylist()
    except KeyError as exc:
        raise ValueError(f"missing parquet column: {column}") from exc
    try:
        matrix = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{column} cannot be converted to a numeric matrix") from exc
    if matrix.shape != (expected_rows, 7):
        fail(f"{column} shape must be ({expected_rows}, 7), got {matrix.shape}")
    if not np.isfinite(matrix).all():
        fail(f"{column} contains NaN or Inf")
    return matrix


def as_vector(table, column: str, expected_rows: int, dtype=None) -> np.ndarray:
    try:
        values = table.column(column).to_pylist()
    except KeyError as exc:
        raise ValueError(f"missing parquet column: {column}") from exc
    vector = np.asarray(values, dtype=dtype)
    if vector.shape != (expected_rows,):
        fail(f"{column} shape must be ({expected_rows},), got {vector.shape}")
    return vector


def validate_physical_schema(table: pa.Table, episode_index: int) -> None:
    for column, expected_type in EXPECTED_COLUMN_TYPES.items():
        try:
            actual_type = table.schema.field(column).type
        except KeyError as exc:
            raise ValueError(f"missing parquet column: {column}") from exc
        if actual_type != expected_type:
            fail(
                f"episode {episode_index} parquet {column} physical dtype must be "
                f"{expected_type}, got {actual_type}"
            )


def validate_capture_manifest(
    root: Path,
    contract: dict,
    info: dict,
    total_episodes: int,
    total_frames: int,
) -> list[str]:
    warnings: list[str] = []
    path = root / "meta" / "arx_capture.json"
    if not path.exists():
        fail(
            "meta/arx_capture.json is required; action provenance and camera synchronization "
            "must be auditable"
        )
    manifest = load_json(path)
    expected_values = {
        "schema_version": contract["schema_version"],
        "source_format": "arx-raw-v1",
        "fps": contract["fps"],
        "camera_keys": contract["camera_keys"],
        "video_codec": contract["video_codec"],
        "video_pix_fmt": contract["video_pix_fmt"],
        "timestamp_policy": "canonical_frame_index_over_fps",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
    }
    for key, expected in expected_values.items():
        if manifest.get(key) != expected:
            fail(f"meta/arx_capture.json {key} must be {expected!r}, got {manifest.get(key)!r}")
    if manifest.get("action_semantics") != "absolute_command_target":
        fail("meta/arx_capture.json action_semantics must be absolute_command_target")
    action_source = manifest.get("action_source")
    if action_source not in contract["allowed_action_sources"]:
        fail(
            f"unsupported action_source={action_source!r}; expected one of "
            f"{contract['allowed_action_sources']}"
        )
    if manifest.get("camera_color_order") != "RGB":
        fail("meta/arx_capture.json camera_color_order must be RGB")
    if manifest.get("joint_names") != contract["joint_names"]:
        fail("meta/arx_capture.json joint_names do not match the ARX contract")
    if manifest.get("state_units") != contract["units"]:
        fail("meta/arx_capture.json state_units do not match the ARX SI-unit contract")
    if manifest.get("action_units") != contract["units"]:
        fail("meta/arx_capture.json action_units do not match the ARX SI-unit contract")
    if not isinstance(manifest.get("video_encoder"), str) or not manifest["video_encoder"]:
        fail("meta/arx_capture.json must record the capture video_encoder")
    source_range = manifest.get("source_timestamp_start_seconds")
    if not isinstance(source_range, dict):
        fail("meta/arx_capture.json source_timestamp_start_seconds must be an object")
    source_min = source_range.get("min")
    source_max = source_range.get("max")
    if not all(
        isinstance(value, (int, float)) and math.isfinite(value)
        for value in (source_min, source_max)
    ):
        fail("meta/arx_capture.json source timestamp range must be finite")
    if source_min > source_max:
        fail("meta/arx_capture.json source timestamp range is reversed")

    fps = float(info["fps"])
    max_camera_skew = float(contract["camera_timestamp_max_skew_frames"]) / fps
    camera_counts = manifest.get("camera_timestamp_episode_counts")
    if not isinstance(camera_counts, dict):
        fail("meta/arx_capture.json camera_timestamp_episode_counts must be an object")
    for camera in contract["camera_keys"]:
        if camera_counts.get(camera) != total_episodes:
            fail(
                f"camera {camera} timestamps cover {camera_counts.get(camera)!r} episodes; "
                f"expected {total_episodes}"
            )
    for key in ("max_camera_master_skew_seconds", "max_camera_pair_skew_seconds"):
        value = manifest.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            fail(f"meta/arx_capture.json {key} must be a finite number")
        if value > max_camera_skew:
            fail(
                f"meta/arx_capture.json {key}={value:.6f}s exceeds "
                f"{max_camera_skew:.6f}s"
            )
    max_source_jitter = manifest.get("max_source_timestamp_jitter_seconds")
    max_timestamp_jitter = (1.0 / fps) * float(contract["timestamp_max_tolerance_ratio"])
    if not isinstance(max_source_jitter, (int, float)) or not math.isfinite(max_source_jitter):
        fail("meta/arx_capture.json max_source_timestamp_jitter_seconds must be finite")
    if max_source_jitter > max_timestamp_jitter:
        fail(
            "meta/arx_capture.json source timestamp jitter exceeds the fixed ARX contract"
        )
    return warnings


def decode_video_samples(path: Path, frame_count: int, height: int, width: int) -> None:
    from gr00t.utils.video_utils import get_frames_by_indices

    indices = sorted({0, frame_count // 2, frame_count - 1})
    frames = get_frames_by_indices(str(path), indices)
    if frames.shape != (len(indices), height, width, 3):
        fail(
            f"decoded video shape mismatch for {path}: "
            f"expected {(len(indices), height, width, 3)}, got {frames.shape}"
        )
    if frames.dtype != np.uint8:
        fail(f"decoded video dtype must be uint8 for {path}, got {frames.dtype}")


def validate_runtime(
    root: Path,
    contract_path: Path,
    max_episodes: int,
    decode_samples: bool,
) -> None:
    validate_metadata(root, require_stats=False)
    contract = load_json(contract_path)
    info = load_json(root / "meta" / "info.json")
    episodes = load_jsonl(root / "meta" / "episodes.jsonl")
    tasks = load_jsonl(root / "meta" / "tasks.jsonl")
    task_map: dict[int, str] = {}
    for row in tasks:
        task_index = int(row["task_index"])
        task_text = row.get("task")
        if not isinstance(task_text, str) or not task_text.strip():
            fail(f"tasks.jsonl task_index={task_index} has an empty task string")
        task_map[task_index] = task_text
    task_ids = set(task_map)
    total_episodes = len(episodes)
    try:
        total_frames = sum(int(record["length"]) for record in episodes)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("episodes.jsonl contains an invalid length") from exc
    if info.get("total_frames") != total_frames:
        fail(
            f"info.total_frames={info.get('total_frames')!r} disagrees with "
            f"episodes.jsonl total={total_frames}"
        )
    if info.get("total_tasks") != len(tasks):
        fail(
            f"info.total_tasks={info.get('total_tasks')!r} disagrees with "
            f"tasks.jsonl count={len(tasks)}"
        )
    expected_chunks = math.ceil(total_episodes / int(info["chunks_size"]))
    if info.get("total_chunks") != expected_chunks:
        fail(
            f"info.total_chunks={info.get('total_chunks')!r}; expected {expected_chunks}"
        )
    expected_videos = total_episodes * len(contract["camera_keys"])
    if info.get("total_videos") != expected_videos:
        fail(
            f"info.total_videos={info.get('total_videos')!r}; expected {expected_videos}"
        )
    episode_tasks: dict[int, str] = {}
    known_task_texts = set(task_map.values())
    for record in episodes:
        episode_index = int(record["episode_index"])
        task_texts = record.get("tasks")
        if not isinstance(task_texts, list) or len(task_texts) != 1:
            fail(f"episode {episode_index} must contain exactly one tasks.jsonl task string")
        task_text = task_texts[0]
        if task_text not in known_task_texts:
            fail(f"episode {episode_index} references unknown task text {task_text!r}")
        episode_tasks[episode_index] = task_text
    fps = float(info["fps"])
    expected_fps = float(contract["fps"])
    if not math.isclose(fps, expected_fps, rel_tol=0.0, abs_tol=1e-6):
        fail(f"dataset fps={fps} does not match the fixed ARX contract fps={expected_fps}")

    warnings = validate_capture_manifest(
        root,
        contract,
        info,
        total_episodes,
        total_frames,
    )
    lower = np.asarray(contract["lower_limits"], dtype=np.float64)
    upper = np.asarray(contract["upper_limits"], dtype=np.float64)
    limit_tolerance = float(contract["joint_limit_tolerance"])
    expected_dt = 1.0 / fps
    median_tol = expected_dt * float(contract["timestamp_median_tolerance_ratio"])
    max_tol = expected_dt * float(contract["timestamp_max_tolerance_ratio"])
    fps_tol = float(contract["video_fps_tolerance"])

    if max_episodes > 0:
        episodes = episodes[:max_episodes]
    global_next_index = 0
    total_rows = 0
    identical_elements = 0
    compared_elements = 0
    camera_shapes: dict[str, tuple[int, int]] = {}
    state_min = np.full(7, np.inf)
    state_max = np.full(7, -np.inf)
    action_min = np.full(7, np.inf)
    action_max = np.full(7, -np.inf)

    for record in episodes:
        episode_index = int(record["episode_index"])
        expected_rows = int(record["length"])
        if expected_rows < int(contract["action_horizon"]):
            fail(
                f"episode {episode_index} has only {expected_rows} rows; "
                f"need at least action_horizon={contract['action_horizon']}"
            )
        path = parquet_path(root, info, episode_index)
        if not path.is_file():
            fail(f"missing parquet file: {path}")
        table = pq.read_table(path)
        columns = set(table.column_names)
        missing = REQUIRED_COLUMNS - columns
        if missing:
            fail(f"episode {episode_index} is missing parquet columns: {sorted(missing)}")
        validate_physical_schema(table, episode_index)
        if table.num_rows != expected_rows:
            fail(
                f"episode {episode_index} parquet rows={table.num_rows}, "
                f"episodes.jsonl length={expected_rows}"
            )

        state = as_matrix(table, "observation.state", expected_rows)
        action = as_matrix(table, "action", expected_rows)
        timestamp = as_vector(table, "timestamp", expected_rows, np.float64)
        if not np.isfinite(timestamp).all():
            fail(f"episode {episode_index} timestamp contains NaN or Inf")
        deltas = np.diff(timestamp)
        if np.any(deltas <= 0):
            fail(f"episode {episode_index} timestamps are not strictly increasing")
        if len(deltas):
            median_error = abs(float(np.median(deltas)) - expected_dt)
            max_error = float(np.max(np.abs(deltas - expected_dt)))
            if median_error > median_tol:
                fail(
                    f"episode {episode_index} median dt={np.median(deltas):.6f}s "
                    f"does not match {expected_dt:.6f}s"
                )
            if max_error > max_tol:
                fail(
                    f"episode {episode_index} has a timestamp gap/jitter of {max_error:.6f}s "
                    f"beyond tolerance {max_tol:.6f}s"
                )

        frame_indices = as_vector(table, "frame_index", expected_rows, np.int64)
        if not np.array_equal(frame_indices, np.arange(expected_rows)):
            fail(f"frame_index is not 0..L-1 in episode {episode_index}")
        canonical_timestamp = frame_indices.astype(np.float64) / fps
        canonical_tolerance = max(
            1e-6,
            4.0
            * np.finfo(np.float32).eps
            * max(1.0, float(canonical_timestamp[-1])),
        )
        timestamp_error = np.abs(timestamp - canonical_timestamp)
        if float(timestamp_error[0]) > canonical_tolerance or np.any(
            timestamp_error > canonical_tolerance
        ):
            fail(
                f"episode {episode_index} timestamp must equal frame_index/fps and "
                f"start at zero; max error={float(timestamp_error.max()):.9f}s"
            )

        episode_ids = as_vector(table, "episode_index", expected_rows, np.int64)
        if not np.all(episode_ids == episode_index):
            fail(f"episode_index column is wrong in episode {episode_index}")
        indices = as_vector(table, "index", expected_rows, np.int64)
        expected_indices = np.arange(global_next_index, global_next_index + expected_rows)
        if not np.array_equal(indices, expected_indices):
            fail(f"global index column is not contiguous at episode {episode_index}")
        task_index = as_vector(table, "task_index", expected_rows, np.int64)
        if not set(task_index.tolist()).issubset(task_ids):
            fail(f"episode {episode_index} references an unknown task_index")
        unique_task_indices = set(task_index.tolist())
        if len(unique_task_indices) != 1:
            fail(f"episode {episode_index} contains multiple task_index values")
        episode_task_index = next(iter(unique_task_indices))
        if task_map[episode_task_index] != episode_tasks[episode_index]:
            fail(
                f"episode {episode_index} task text {episode_tasks[episode_index]!r} "
                f"does not match parquet task_index={episode_task_index} "
                f"({task_map[episode_task_index]!r})"
            )
        annotation = as_vector(
            table, "annotation.human.task_description", expected_rows, np.int64
        )
        if not np.array_equal(annotation, task_index):
            fail(
                f"annotation.human.task_description disagrees with task_index "
                f"in episode {episode_index}"
            )

        for label, matrix in (("state", state), ("action", action)):
            low_bad = np.argwhere(matrix < lower - limit_tolerance)
            high_bad = np.argwhere(matrix > upper + limit_tolerance)
            if low_bad.size or high_bad.size:
                row, dim = (low_bad[0] if low_bad.size else high_bad[0]).tolist()
                fail(
                    f"episode {episode_index} {label}[{row},{dim}]={matrix[row, dim]:.6f} "
                    f"violates {contract['joint_names'][dim]} limits "
                    f"[{lower[dim]}, {upper[dim]}]"
                )

        state_min = np.minimum(state_min, state.min(axis=0))
        state_max = np.maximum(state_max, state.max(axis=0))
        action_min = np.minimum(action_min, action.min(axis=0))
        action_max = np.maximum(action_max, action.max(axis=0))
        identical_elements += int(np.isclose(state, action, rtol=0.0, atol=1e-8).sum())
        compared_elements += int(state.size)

        for camera in contract["camera_keys"]:
            feature_key = f"observation.images.{camera}"
            feature = info["features"][feature_key]
            expected_height, expected_width, channels = feature["shape"]
            if channels != 3:
                fail(f"{feature_key} must have 3 channels")
            feature_info = feature.get("info", {})
            if feature_info.get("video.codec") != contract["video_codec"]:
                fail(
                    f"{feature_key} info video.codec must be {contract['video_codec']!r}"
                )
            if feature_info.get("video.pix_fmt") != contract["video_pix_fmt"]:
                fail(
                    f"{feature_key} info video.pix_fmt must be "
                    f"{contract['video_pix_fmt']!r}"
                )
            path = video_path(root, info, episode_index, camera)
            if not path.is_file():
                fail(f"missing video: {path}")
            probe = probe_video(path, count_frames=True)
            if probe["frames"] != expected_rows:
                fail(
                    f"{path} has {probe['frames']} frames, but parquet has {expected_rows} rows"
                )
            if (probe["height"], probe["width"]) != (expected_height, expected_width):
                fail(
                    f"{path} resolution {(probe['height'], probe['width'])} does not match "
                    f"info.json {(expected_height, expected_width)}"
                )
            if probe["codec"] != contract["video_codec"]:
                fail(
                    f"{path} codec={probe['codec']!r}; expected "
                    f"{contract['video_codec']!r}"
                )
            if probe["pix_fmt"] != contract["video_pix_fmt"]:
                fail(
                    f"{path} pixel format={probe['pix_fmt']!r}; expected "
                    f"{contract['video_pix_fmt']!r}"
                )
            if not math.isclose(probe["fps"], fps, rel_tol=0.0, abs_tol=fps_tol):
                fail(f"{path} fps={probe['fps']:.6f} does not match dataset fps={fps}")
            expected_duration = expected_rows / fps
            if (
                probe["duration"] > 0
                and abs(probe["duration"] - expected_duration) > expected_dt
            ):
                fail(
                    f"{path} duration={probe['duration']:.6f}s is inconsistent with "
                    f"{expected_rows} frames at {fps:g} FPS"
                )
            shape = (probe["height"], probe["width"])
            previous_shape = camera_shapes.setdefault(camera, shape)
            if previous_shape != shape:
                fail(f"camera {camera} changes resolution across episodes")
            if decode_samples:
                decode_video_samples(path, expected_rows, expected_height, expected_width)

        global_next_index += expected_rows
        total_rows += expected_rows
        print(f"[PASS] episode {episode_index:06d}: rows/videos={expected_rows}")

    copy_ratio = identical_elements / compared_elements if compared_elements else 0.0
    if copy_ratio > 0.999:
        fail(
            f"action equals feedback state for {copy_ratio:.3%} of all values; "
            "record absolute command targets, not copied observations"
        )
    if copy_ratio > 0.95:
        warnings.append(
            f"action/state exact equality is unusually high ({copy_ratio:.2%}); verify action provenance"
        )

    print(f"[PASS] runtime contract: episodes={len(episodes)}, rows={total_rows}, fps={fps:g}")
    print(f"       action/state exact-equality ratio: {copy_ratio:.3%}")
    print("       state min:", np.array2string(state_min, precision=5))
    print("       state max:", np.array2string(state_max, precision=5))
    print("       action min:", np.array2string(action_min, precision=5))
    print("       action max:", np.array2string(action_max, precision=5))
    for warning in warnings:
        print(f"[WARN] {warning}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=0,
        help="Validate only the first N episodes (0 validates all).",
    )
    parser.add_argument(
        "--skip-decode",
        action="store_true",
        help="Probe videos but skip GR00T/torchcodec sample-frame decoding.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        validate_runtime(
            args.dataset.expanduser().resolve(),
            args.contract.expanduser().resolve(),
            args.max_episodes,
            not args.skip_decode,
        )
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
