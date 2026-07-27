#!/usr/bin/env python3
"""Exercise the official N1.7 loader against an ARX dataset without training."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.stats import RelativeActionLoader
from gr00t.data.embodiment_tags import EmbodimentTag


def load_config(path: Path):
    spec = importlib.util.spec_from_file_location("arx_r5_runtime_config", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load modality config: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.arx_r5_config


def smoke(dataset: Path, config_path: Path) -> None:
    config = load_config(config_path)
    loader = LeRobotEpisodeLoader(dataset, config)
    if len(loader) == 0:
        raise ValueError("dataset has no episodes")
    stats = loader.get_dataset_statistics()
    relative = np.asarray(stats["relative_action"]["single_arm"]["mean"])
    if relative.shape != (16, 6):
        raise ValueError(f"relative action stats shape must be (16, 6), got {relative.shape}")

    selected = sorted({0, len(loader) // 2, len(loader) - 1})
    for episode_index in selected:
        episode_id = int(loader.episodes_metadata[episode_index]["episode_index"])
        frame_count = int(loader.episodes_metadata[episode_index]["length"])
        frame_indices = np.array(sorted({0, frame_count // 2, frame_count - 1}))
        data = loader._load_parquet_data(episode_id)
        videos = loader._load_video_data(episode_id, frame_indices)
        expected_columns = {
            "state.single_arm",
            "state.gripper",
            "action.single_arm",
            "action.gripper",
            "language.annotation.human.task_description",
        }
        missing = expected_columns - set(data.columns)
        if missing:
            raise ValueError(f"episode {episode_id} official loader is missing {sorted(missing)}")
        if len(data) != frame_count:
            raise ValueError(
                f"episode {episode_id} loader rows={len(data)}, expected {frame_count}"
            )
        for camera in ("front", "wrist"):
            frames = videos[camera]
            if frames.shape[0] != len(frame_indices) or frames.shape[-1] != 3:
                raise ValueError(f"episode {episode_id} invalid decoded {camera} shape {frames.shape}")
        print(f"[PASS] official loader episode {episode_id}: rows={frame_count}")

    relative_loader = RelativeActionLoader(
        dataset, EmbodimentTag.NEW_EMBODIMENT, "single_arm"
    )
    chunks = relative_loader.load_relative_actions(0)
    if not chunks or np.asarray(chunks[0]).shape != (16, 6):
        raise ValueError("official relative-action loader did not produce a (16, 6) chunk")
    if not np.isfinite(np.asarray(chunks)).all():
        raise ValueError("official relative-action loader produced NaN or Inf")
    print("[PASS] official relative-action loader: chunk=(16, 6)")
    print("[PASS] ARX dataset is loadable by the pinned GR00T N1.7 pipeline")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        smoke(args.dataset.expanduser().resolve(), args.config.expanduser().resolve())
    except (AssertionError, KeyError, TypeError, ValueError, OSError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
