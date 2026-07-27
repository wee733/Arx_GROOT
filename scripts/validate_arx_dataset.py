#!/usr/bin/env python3
"""Validate the metadata-level GR00T contract for an ARX-R5 dataset."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import sys


EXPECTED_JOINTS = [f"joint{i}" for i in range(1, 7)]
EXPECTED_MODALITY = {
    "state": {"single_arm": {"start": 0, "end": 6}, "gripper": {"start": 6, "end": 7}},
    "action": {"single_arm": {"start": 0, "end": 6}, "gripper": {"start": 6, "end": 7}},
    "video": {
        "front": {"original_key": "observation.images.front"},
        "wrist": {"original_key": "observation.images.wrist"},
    },
    "annotation": {"human.task_description": {"original_key": "task_index"}},
}


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f"missing file: {path}")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise ValueError(f"missing file: {path}")
    rows = []
    for line_number, raw in enumerate(path.read_text().splitlines(), 1):
        if not raw.strip():
            continue
        try:
            rows.append(json.loads(raw))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
    if not rows:
        raise ValueError(f"empty JSONL file: {path}")
    return rows


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def list_shape(value: object) -> tuple[int, ...]:
    shape = []
    while isinstance(value, list):
        shape.append(len(value))
        value = value[0] if value else None
    return tuple(shape)


def require_numeric_shape(value: object, expected: tuple[int, ...], label: str) -> None:
    require(list_shape(value) == expected, f"{label} shape must be {expected}, got {list_shape(value)}")

    def flatten(item: object):
        if isinstance(item, list):
            for child in item:
                yield from flatten(child)
        else:
            yield item

    values = list(flatten(value))
    require(
        all(isinstance(item, (int, float)) and math.isfinite(item) for item in values),
        f"{label} contains a non-finite or non-numeric value",
    )


def stats_fingerprint(feature_name: str, feature_meta: dict) -> str:
    payload = {
        "feature": feature_name,
        "dtype": feature_meta.get("dtype"),
        "shape": feature_meta.get("shape"),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def relative_fingerprint() -> str:
    payload = {
        "embodiment_tag": "new_embodiment",
        "action_key": "single_arm",
        "action_delta_indices": list(range(16)),
        "state_delta_indices": [0],
        "rep": "RELATIVE",
        "type": "NON_EEF",
        "format": "DEFAULT",
        "state_key": None,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def validate(root: Path, *, require_stats: bool = True) -> None:
    meta = root / "meta"
    info = load_json(meta / "info.json")
    modality = load_json(meta / "modality.json")
    require(modality == EXPECTED_MODALITY, "meta/modality.json does not match the ARX 6+1 contract")

    features = info.get("features", {})
    state = features.get("observation.state", {})
    action = features.get("action", {})
    require(state.get("dtype") == "float32", f"observation.state dtype must be float32, got {state.get('dtype')}")
    require(action.get("dtype") == "float32", f"action dtype must be float32, got {action.get('dtype')}")
    require(state.get("shape") == [7], f"observation.state shape must be [7], got {state.get('shape')}")
    require(action.get("shape") == [7], f"action shape must be [7], got {action.get('shape')}")

    for label, feature in (("state", state), ("action", action)):
        names = feature.get("names")
        if names is not None:
            require(len(names) == 7, f"{label} must name exactly 7 dimensions")
            for index, joint in enumerate(EXPECTED_JOINTS):
                require(
                    re.search(rf"(?:^|[./]){joint}(?:[./]|$)", names[index]) is not None,
                    f"{label} dimension {index + 1} must name {joint}; got {names[index]}",
                )
            require(
                re.search(r"(?:^|[./])gripper(?:[./]|$)", names[6], re.IGNORECASE) is not None,
                f"{label} dimension 7 must name the gripper; got {names[6]}",
            )

    fps = info.get("fps")
    require(isinstance(fps, (int, float)) and fps > 0, f"invalid fps: {fps}")
    for camera in ("front", "wrist"):
        key = f"observation.images.{camera}"
        feature = features.get(key, {})
        require(feature.get("dtype") == "video", f"{key} dtype must be video")
        shape = feature.get("shape")
        require(
            isinstance(shape, list) and len(shape) == 3 and shape[0] > 0 and shape[1] > 0 and shape[2] == 3,
            f"{key} shape must be [H,W,3], got {shape}",
        )
        video_fps = feature.get("info", {}).get("video.fps")
        require(video_fps == fps, f"{key} video.fps={video_fps} does not match dataset fps={fps}")

    tasks = load_jsonl(meta / "tasks.jsonl")
    episodes = load_jsonl(meta / "episodes.jsonl")
    task_indices = [row.get("task_index") for row in tasks]
    episode_indices = [row.get("episode_index") for row in episodes]
    require(task_indices == list(range(len(tasks))), f"task_index must be contiguous from zero: {task_indices}")
    require(
        episode_indices == list(range(len(episodes))),
        f"episode_index must be contiguous from zero: {episode_indices}",
    )
    require(info.get("total_episodes") == len(episodes), "info.total_episodes disagrees with episodes.jsonl")

    if require_stats:
        stats = load_json(meta / "stats.json")
        relative_stats = load_json(meta / "relative_stats.json")
        for feature_name in ("action", "observation.state"):
            require(feature_name in stats, f"stats.json is missing {feature_name}")
            for statistic in ("mean", "std", "min", "max", "q01", "q99"):
                require_numeric_shape(
                    stats[feature_name].get(statistic),
                    (7,),
                    f"stats.{feature_name}.{statistic}",
                )
            fingerprints = stats.get("__fingerprints__", {})
            require(
                fingerprints.get(feature_name)
                == stats_fingerprint(feature_name, features[feature_name]),
                f"stats fingerprint is missing/stale for {feature_name}; recompute with current GA stats.py",
            )
        require("single_arm" in relative_stats, "relative_stats.json is missing single_arm")
        for statistic in ("mean", "std", "min", "max", "q01", "q99"):
            require_numeric_shape(
                relative_stats["single_arm"].get(statistic),
                (16, 6),
                f"relative_stats.single_arm.{statistic}",
            )
        require(
            relative_stats.get("__fingerprints__", {}).get("single_arm")
            == relative_fingerprint(),
            "relative_stats fingerprint is missing/stale for the ARX 16x6 contract",
        )

    parquets = sorted((root / "data").rglob("episode_*.parquet"))
    require(len(parquets) == len(episodes), "parquet episode count disagrees with episodes.jsonl")
    expected_stems = {f"episode_{index:06d}" for index in episode_indices}
    require({path.stem for path in parquets} == expected_stems, "parquet episode filenames are incomplete")
    for camera in ("front", "wrist"):
        videos = sorted((root / "videos").rglob(f"observation.images.{camera}/episode_*.mp4"))
        require(len(videos) == len(episodes), f"{camera} video count disagrees with episodes.jsonl")
        require({path.stem for path in videos} == expected_stems, f"{camera} video episode filenames are incomplete")

    print(f"[PASS] ARX metadata contract: {root}")
    print(f"       fps={fps}, state/action=7D [joint1..joint6, gripper], cameras=front+wrist")
    if require_stats:
        print("       stats horizon=(16,6); episode/video indices are complete")
    else:
        print("       stats check skipped; episode/video indices are complete")
    print(
        "       note: run validate_arx_dataset_runtime.py for parquet values, timestamps, ranges and video frames"
    )


def main() -> int:
    args = sys.argv[1:]
    skip_stats = False
    if "--skip-stats" in args:
        args.remove("--skip-stats")
        skip_stats = True
    if len(args) != 1:
        print(
            f"Usage: {Path(sys.argv[0]).name} [--skip-stats] DATASET_ROOT",
            file=sys.stderr,
        )
        return 2
    try:
        validate(Path(args[0]).expanduser().resolve(), require_stats=not skip_stats)
    except ValueError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
