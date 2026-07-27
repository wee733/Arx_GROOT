#!/usr/bin/env python3
"""Verify that the fixed GR00T and Cosmos caches resolve through runtime APIs offline."""

from __future__ import annotations

import os


# Set these before importing GR00T, Transformers, or Hugging Face Hub. This
# check must never turn a partial-cache failure into an outbound request.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ["GROOT_PATCH_MISTRAL"] = "1"

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402


MODELS = (
    "nvidia/GR00T-N1.7-3B",
    "nvidia/Cosmos-Reason2-2B",
)


def main() -> None:
    for model_id in MODELS:
        snapshot = snapshot_download(model_id, local_files_only=True)
        config = hf_hub_download(model_id, "config.json", local_files_only=True)
        print(f"[PASS] default-revision offline snapshot: {model_id} -> {snapshot}")
        print(f"[PASS] config resolved by model ID: {config}")

    # Importing this module registers GR00T's custom Auto classes and installs
    # its guarded tokenizer compatibility patch enabled above.
    import gr00t.model  # noqa: F401, E402
    from transformers import AutoConfig, AutoProcessor  # noqa: E402

    base_config = AutoConfig.from_pretrained(MODELS[0], local_files_only=True)
    base_processor = AutoProcessor.from_pretrained(MODELS[0], local_files_only=True)
    cosmos_config = AutoConfig.from_pretrained(MODELS[1], local_files_only=True)
    cosmos_processor = AutoProcessor.from_pretrained(MODELS[1], local_files_only=True)

    print(f"[PASS] base config: {type(base_config).__name__}")
    print(f"[PASS] base processor: {type(base_processor).__name__}")
    print(f"[PASS] nested Cosmos processor: {type(base_processor.processor).__name__}")
    print(f"[PASS] Cosmos config: {type(cosmos_config).__name__}")
    print(f"[PASS] Cosmos processor: {type(cosmos_processor).__name__}")
    print("[PASS] model IDs are runtime-loadable with outbound access disabled")


if __name__ == "__main__":
    main()
