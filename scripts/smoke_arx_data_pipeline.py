#!/usr/bin/env python3
"""CPU-only synthetic smoke test for the complete ARX data handoff pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
from typing import Callable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from arx_dataset_utils import DEFAULT_CONTRACT, load_json
from arx_raw_recorder import ArxRawRecorder
from convert_arx_raw_to_lerobot import convert
from validate_arx_dataset_runtime import validate_runtime


FPS = 30
FRAMES = 20
HEIGHT = 48
WIDTH = 64


def expect_value_error(label: str, operation: Callable[[], None], needle: str) -> None:
    try:
        operation()
    except ValueError as exc:
        if needle not in str(exc):
            raise AssertionError(
                f"{label}: expected error containing {needle!r}, got {exc!r}"
            ) from exc
        print(f"[PASS] rejected {label}: {exc}")
        return
    raise AssertionError(f"{label}: expected ValueError")


def rgb_frame(frame_index: int, *, wrist: bool) -> np.ndarray:
    yy, xx = np.indices((HEIGHT, WIDTH), dtype=np.uint16)
    offset = 71 if wrist else 13
    return np.stack(
        [
            (xx * 3 + frame_index * 11 + offset) % 256,
            (yy * 5 + frame_index * 7 + offset * 2) % 256,
            ((xx + yy) * 2 + frame_index * 17 + offset * 3) % 256,
        ],
        axis=-1,
    ).astype(np.uint8)


def state_action(frame_index: int, contract: dict) -> tuple[np.ndarray, np.ndarray]:
    lower = np.asarray(contract["lower_limits"], dtype=np.float32)
    upper = np.asarray(contract["upper_limits"], dtype=np.float32)
    alpha = frame_index / (FRAMES - 1)
    state = lower + (upper - lower) * (0.15 + 0.35 * alpha)
    action = lower + (upper - lower) * (0.85 - 0.30 * alpha)
    if frame_index == 0:
        state = lower.copy()
    if frame_index == FRAMES - 1:
        action = upper.copy()
    return state.astype(np.float32), action.astype(np.float32)


def append_frames(
    recorder: ArxRawRecorder,
    count: int,
    contract: dict,
    *,
    global_time_origin: float,
) -> None:
    for frame_index in range(count):
        state, action = state_action(min(frame_index, FRAMES - 1), contract)
        timestamp = global_time_origin + frame_index / FPS
        recorder.append(
            front_rgb=rgb_frame(frame_index, wrist=False),
            wrist_rgb=rgb_frame(frame_index, wrist=True),
            state=state,
            action=action,
            timestamp=timestamp,
            front_timestamp=timestamp + 0.002,
            wrist_timestamp=timestamp - 0.002,
        )


def check_short_episode_cleanup(root: Path, ffmpeg: str, contract: dict) -> None:
    recorder = ArxRawRecorder(root, ffmpeg=ffmpeg)
    recorder.start_episode("short episode must be rejected")
    append_frames(recorder, 4, contract, global_time_origin=100.0)
    expect_value_error(
        "successful episode shorter than action horizon",
        lambda: recorder.end_episode(success=True),
        "at least 16 frames",
    )
    leftovers = list((root / "episodes").iterdir())
    if leftovers:
        raise AssertionError(f"short episode cleanup left files behind: {leftovers}")
    print("[PASS] failed episode cleanup removes .recording data")


def check_gap_numbering(root: Path, ffmpeg: str) -> None:
    recorder = ArxRawRecorder(root, ffmpeg=ffmpeg)
    (root / "episodes" / "episode_000000").mkdir()
    (root / "episodes" / "episode_000002").mkdir()
    index = recorder.start_episode("numbering gap test")
    if index != 3:
        raise AssertionError(f"next episode index must be max+1=3, got {index}")
    recorder.abort_episode()
    expect_value_error(
        "reserved episode metadata override",
        lambda: recorder.start_episode(
            "metadata test", metadata={"episode_index": 99}
        ),
        "reserved episode fields",
    )
    print("[PASS] episode numbering uses max(existing)+1")


def record_valid_raw(root: Path, ffmpeg: str, contract: dict) -> None:
    recorder = ArxRawRecorder(root, ffmpeg=ffmpeg)
    recorder.start_episode(
        "pick up the red cube and place it in the bowl",
        metadata={"scene": "synthetic-smoke"},
    )
    append_frames(recorder, FRAMES, contract, global_time_origin=500.0)
    episode_index = recorder.end_episode(success=True, notes="CPU synthetic smoke")
    if episode_index != 0:
        raise AssertionError(f"first valid episode index must be zero, got {episode_index}")

    trajectory = root / "episodes" / "episode_000000" / "trajectory.npz"
    with np.load(trajectory, allow_pickle=False) as payload:
        timestamp = np.asarray(payload["timestamp"])
        front_timestamp = np.asarray(payload["front_timestamp"])
        wrist_timestamp = np.asarray(payload["wrist_timestamp"])
    if timestamp[0] != 0.0 or not np.allclose(timestamp, np.arange(FRAMES) / FPS):
        raise AssertionError("recorder did not normalize the global sim clock per episode")
    if not np.isclose(front_timestamp[0], 0.002) or not np.isclose(
        wrist_timestamp[0], -0.002
    ):
        raise AssertionError("camera timestamps were not normalized on the master clock")
    dataset_meta = load_json(root / "dataset.json")
    print(
        "[PASS] recorder emitted normalized 30 Hz raw-v1 with H.264 encoder "
        f"{dataset_meta['video_encoder']}"
    )


def remove_wrist_timestamp(raw_root: Path) -> None:
    trajectory = raw_root / "episodes" / "episode_000000" / "trajectory.npz"
    with np.load(trajectory, allow_pickle=False) as payload:
        arrays = {
            name: np.asarray(payload[name]).copy()
            for name in payload.files
            if name != "wrist_timestamp"
        }
    np.savez_compressed(trajectory, **arrays)


def mutate_joint2_below_limit(raw_root: Path) -> None:
    trajectory = raw_root / "episodes" / "episode_000000" / "trajectory.npz"
    with np.load(trajectory, allow_pickle=False) as payload:
        arrays = {name: np.asarray(payload[name]).copy() for name in payload.files}
    arrays["action"][3, 1] = -0.002
    np.savez_compressed(trajectory, **arrays)


def check_validator_negative_cases(dataset: Path, contract_path: Path) -> None:
    parquet = dataset / "data" / "chunk-000" / "episode_000000.parquet"
    original_table = pq.read_table(parquet)
    pq.write_table(original_table.drop(["frame_index"]), parquet, compression="zstd")
    expect_value_error(
        "missing frame_index",
        lambda: validate_runtime(dataset, contract_path, 0, False),
        "missing parquet columns",
    )
    pq.write_table(original_table, parquet, compression="zstd")

    episodes_path = dataset / "meta" / "episodes.jsonl"
    original_episodes = episodes_path.read_text()
    record = json.loads(original_episodes)
    record["tasks"] = ["unknown synthetic task"]
    episodes_path.write_text(json.dumps(record) + "\n")
    expect_value_error(
        "episode/task mapping mismatch",
        lambda: validate_runtime(dataset, contract_path, 0, False),
        "references unknown task text",
    )
    episodes_path.write_text(original_episodes)

    columns = []
    for name in original_table.column_names:
        column = original_table[name]
        if name == "timestamp":
            column = column.cast("double")
        columns.append(column)
    wrong_dtype = pa.Table.from_arrays(columns, names=original_table.column_names)
    pq.write_table(wrong_dtype, parquet, compression="zstd")
    expect_value_error(
        "wrong timestamp physical dtype",
        lambda: validate_runtime(dataset, contract_path, 0, False),
        "physical dtype must be float",
    )
    pq.write_table(original_table, parquet, compression="zstd")


def smoke(
    ffmpeg: str,
    contract_path: Path,
    work_dir: Path | None,
    keep_dataset: Path | None,
) -> None:
    if keep_dataset is not None and keep_dataset.exists():
        raise ValueError(f"--keep-dataset target already exists: {keep_dataset}")
    contract = load_json(contract_path)
    temporary_parent = None if work_dir is None else str(work_dir)
    with tempfile.TemporaryDirectory(prefix="arx-data-smoke-", dir=temporary_parent) as tmp:
        base = Path(tmp)
        check_short_episode_cleanup(base / "short", ffmpeg, contract)
        check_gap_numbering(base / "gaps", ffmpeg)

        raw = base / "raw"
        record_valid_raw(raw, ffmpeg, contract)
        dataset = base / "lerobot"
        convert(raw, dataset, contract_path)
        capture_manifest = load_json(dataset / "meta" / "arx_capture.json")
        if capture_manifest["source_timestamp_start_seconds"] != {
            "min": 500.0,
            "max": 500.0,
        }:
            raise AssertionError("capture manifest lost the recorder's global time origin")
        validate_runtime(dataset, contract_path, 0, False)

        invalid_raw = base / "raw-invalid-joint2"
        shutil.copytree(raw, invalid_raw)
        mutate_joint2_below_limit(invalid_raw)
        expect_value_error(
            "joint2 below URDF lower limit",
            lambda: convert(invalid_raw, base / "invalid-output", contract_path),
            "joint2 limits [0.0, 3.0]",
        )
        missing_camera_ts = base / "raw-missing-wrist-timestamp"
        shutil.copytree(raw, missing_camera_ts)
        remove_wrist_timestamp(missing_camera_ts)
        expect_value_error(
            "missing wrist camera timestamps",
            lambda: convert(
                missing_camera_ts,
                base / "missing-camera-timestamp-output",
                contract_path,
            ),
            "missing arrays: ['wrist_timestamp']",
        )
        check_validator_negative_cases(dataset, contract_path)
        if keep_dataset is not None:
            keep_dataset.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(dataset, keep_dataset)
            print(f"[PASS] kept synthetic LeRobot dataset: {keep_dataset}")

    print("[PASS] ARX recorder -> converter -> runtime validator CPU smoke complete")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="Optional parent for temporary data; contents are still removed on exit.",
    )
    parser.add_argument(
        "--keep-dataset",
        type=Path,
        help="Copy the restored valid synthetic LeRobot dataset to this new path.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    smoke(
        args.ffmpeg,
        args.contract.expanduser().resolve(),
        None if args.work_dir is None else args.work_dir.expanduser().resolve(),
        None
        if args.keep_dataset is None
        else args.keep_dataset.expanduser().resolve(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
