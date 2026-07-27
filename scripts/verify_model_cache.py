#!/usr/bin/env python3
"""Verify fixed, offline-loadable GR00T N1.7 and Cosmos HF snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


EXPECTED = {
    "models--nvidia--GR00T-N1.7-3B": {
        "revision": "2fc962b973bccdd5d8ce4f67cc63b264d6886495",
        "files": {
            "model-00001-of-00002.safetensors": "8a1a1d8a33c99103c7c80c136073c5bb8bfe9ca8f7a970c93c033ea89742906d",
            "model-00002-of-00002.safetensors": "c3f61940deb2007ba1ad7743013b57f0f8462356151db9655175d7aca2d40661",
        },
        "required_files": (
            "config.json",
            "embodiment_id.json",
            "model.safetensors.index.json",
            "processor_config.json",
            "statistics.json",
        ),
    },
    "models--nvidia--Cosmos-Reason2-2B": {
        "revision": "9ce19a195e423419c349abfc86fd07178b230561",
        "files": {
            "model.safetensors": "fa5a6e6ef4fce40216b185cc48a3b24d31637ac3e2ba69c107ed1f389c1e6ede",
        },
        "required_files": (
            "chat_template.json",
            "config.json",
            "generation_config.json",
            "merges.txt",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "video_preprocessor_config.json",
            "vocab.json",
        ),
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify(hf_home: Path, fast: bool) -> None:
    hub = hf_home / "hub"
    for model_dir_name, model in EXPECTED.items():
        model_root = hub / model_dir_name
        revision = model["revision"]
        snapshot = model_root / "snapshots" / revision
        if not snapshot.is_dir():
            raise ValueError(f"missing fixed snapshot: {snapshot}")
        main_ref = model_root / "refs" / "main"
        if not main_ref.is_file():
            raise ValueError(
                f"missing {main_ref}; offline loading by model ID requires refs/main"
            )
        # huggingface_hub uses refs/main verbatim when resolving the default
        # revision. A trailing newline is therefore not harmless: explicit
        # commit lookup works, while normal from_pretrained(repo_id) fails.
        ref_value = main_ref.read_text()
        if ref_value != revision:
            raise ValueError(
                f"{main_ref} must contain exactly the 40-character revision "
                f"{revision!r}, got {ref_value!r}"
            )
        print(f"[PASS] refs/main: {model_dir_name}@{revision}")

        for filename in model["required_files"]:
            path = snapshot / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"missing or empty runtime file: {path}")
            if path.suffix == ".json":
                try:
                    json.loads(path.read_text())
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON runtime file: {path}: {exc}") from exc
        print(
            f"[PASS] runtime config/tokenizer files: {model_dir_name} "
            f"({len(model['required_files'])})"
        )

        for filename, expected_hash in model["files"].items():
            path = snapshot / filename
            if not path.exists():
                raise ValueError(f"missing weight file: {path}")
            if path.stat().st_size < 100 * 1024 * 1024:
                raise ValueError(f"weight file is implausibly small: {path}")
            if fast:
                print(f"[PASS] present: {path} ({path.stat().st_size:,} bytes)")
                continue
            actual_hash = sha256(path)
            if actual_hash != expected_hash:
                raise ValueError(
                    f"SHA-256 mismatch for {path}: got {actual_hash}, expected {expected_hash}"
                )
            print(f"[PASS] SHA-256: {path}")

        index_path = snapshot / "model.safetensors.index.json"
        if index_path.is_file():
            index = json.loads(index_path.read_text())
            referenced_shards = set(index.get("weight_map", {}).values())
            expected_shards = set(model["files"])
            if referenced_shards != expected_shards:
                raise ValueError(
                    f"{index_path} references {sorted(referenced_shards)}, "
                    f"expected {sorted(expected_shards)}"
                )
            print(f"[PASS] weight index references the fixed shards: {index_path}")
    print("[PASS] fixed GR00T N1.7 base and gated Cosmos cache are complete")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hf_home", type=Path)
    parser.add_argument("--fast", action="store_true", help="Check paths and sizes, not hashes.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        verify(args.hf_home.expanduser().resolve(), args.fast)
    except (OSError, ValueError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
