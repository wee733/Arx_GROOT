SHELL := /usr/bin/env bash

.PHONY: help preflight hf-login verify-data verify-runtime verify-model-cache setup replay-smoke open-loop server client \
	setup-libero setup-simplerenv simplerenv-server simplerenv-client \
	isaaclab-mimic-smoke convert-arx validate-arx validate-arx-runtime prepare-arx \
	arx-data-smoke arx-stats finetune-arx finetune-arx-smoke arx-open-loop audit

help:
	@echo "GR00T N1.7 local workflow"
	@echo "  make preflight       Check GPU, disk, Hugging Face access and dependencies"
	@echo "  make hf-login        Log in using the HF_HOME configured in .env"
	@echo "  make verify-data     Validate the official LFS demo data without loading a model"
	@echo "  make verify-runtime  Verify imports, CUDA visibility, flash-attn and video decode"
	@echo "  make verify-model-cache Verify fixed base/Cosmos snapshots and SHA-256"
	@echo "  make setup           Create the pinned official uv environment"
	@echo "  make replay-smoke    Exercise ZMQ server/client with ReplayPolicy (no weights)"
	@echo "  make open-loop       Run the official DROID open-loop N1.7 baseline"
	@echo "  make server          Start the official N1.7 policy server"
	@echo "  make client          Evaluate DROID data against a running server"
	@echo "  make setup-libero    Create the official LIBERO evaluation environment"
	@echo "  make setup-simplerenv Create the official SimplerEnv evaluation environment"
	@echo "  make simplerenv-server Start the official Fractal policy server"
	@echo "  make simplerenv-client Run one SimplerEnv Fractal rollout"
	@echo "  make isaaclab-mimic-smoke Replay one official Franka Mimic demonstration"
	@echo "  make arx-stats DATASET=/path Compute current N1.7 statistics for ARX data"
	@echo "  make validate-arx DATASET=/path Validate an ARX LeRobot-v2 dataset contract"
	@echo "  make validate-arx-runtime DATASET=/path Read every parquet/video and decode samples"
	@echo "  make convert-arx RAW=/path DATASET=/path Convert portable ARX raw-v1 to LeRobot-v2"
	@echo "  make arx-data-smoke CPU-only synthetic recorder/converter/validator regression"
	@echo "  make prepare-arx DATASET=/path Full data gate, fresh stats, official loader smoke"
	@echo "  make finetune-arx DATASET=/path Validate, compute stats, and fine-tune ARX"
	@echo "  make finetune-arx-smoke DATASET=/path OUTPUT_DIR=/path Run a 2-step real-model smoke"
	@echo "  make arx-open-loop DATASET=/path CHECKPOINT=/path Evaluate a trained checkpoint"
	@echo "  make audit           Print a compact, non-mutating environment audit"

preflight:
	@bash scripts/preflight.sh

hf-login:
	@bash scripts/hf_login.sh

verify-data:
	@bash scripts/verify_official_data.sh

verify-runtime:
	@bash scripts/verify_runtime.sh

verify-model-cache:
	@source scripts/common.sh && python3 scripts/verify_model_cache.py "$$HF_HOME"
	@source scripts/common.sh && run_uv python scripts/verify_model_runtime.py

setup:
	@bash scripts/setup_gr00t.sh

replay-smoke:
	@bash scripts/run_replay_smoke.sh

open-loop:
	@bash scripts/run_open_loop.sh

server:
	@bash scripts/run_server.sh

client:
	@bash scripts/run_open_loop_client.sh

setup-libero:
	@bash scripts/setup_sim_benchmark.sh libero

setup-simplerenv:
	@bash scripts/setup_sim_benchmark.sh simplerenv

simplerenv-server:
	@bash scripts/run_simplerenv_server.sh

simplerenv-client:
	@bash scripts/run_simplerenv_client.sh

isaaclab-mimic-smoke:
	@bash scripts/run_isaaclab_mimic_smoke.sh

arx-stats:
	@test -n "$(DATASET)" || (echo "Usage: make arx-stats DATASET=/path/to/dataset" >&2; exit 2)
	@DATASET="$(DATASET)" bash scripts/compute_arx_stats.sh

validate-arx:
	@test -n "$(DATASET)" || (echo "Usage: make validate-arx DATASET=/path/to/dataset" >&2; exit 2)
	@python3 scripts/validate_arx_dataset.py "$(DATASET)"

validate-arx-runtime:
	@test -n "$(DATASET)" || (echo "Usage: make validate-arx-runtime DATASET=/path/to/dataset" >&2; exit 2)
	@source scripts/common.sh && run_uv python scripts/validate_arx_dataset_runtime.py "$(DATASET)"

convert-arx:
	@test -n "$(RAW)" || (echo "Usage: make convert-arx RAW=/path/raw DATASET=/path/output" >&2; exit 2)
	@test -n "$(DATASET)" || (echo "Usage: make convert-arx RAW=/path/raw DATASET=/path/output" >&2; exit 2)
	@source scripts/common.sh && run_uv python scripts/convert_arx_raw_to_lerobot.py "$(RAW)" "$(DATASET)"

arx-data-smoke:
	@source scripts/common.sh && run_uv python scripts/smoke_arx_data_pipeline.py

prepare-arx:
	@test -n "$(DATASET)" || (echo "Usage: make prepare-arx DATASET=/path/to/dataset" >&2; exit 2)
	@DATASET="$(DATASET)" bash scripts/prepare_arx_dataset.sh

finetune-arx:
	@test -n "$(DATASET)" || (echo "Usage: make finetune-arx DATASET=/path/to/dataset" >&2; exit 2)
	@DATASET="$(DATASET)" bash scripts/finetune_arx.sh

finetune-arx-smoke:
	@test -n "$(DATASET)" || (echo "Usage: make finetune-arx-smoke DATASET=/path OUTPUT_DIR=/path" >&2; exit 2)
	@test -n "$(OUTPUT_DIR)" || (echo "Set a new empty OUTPUT_DIR for the smoke checkpoint" >&2; exit 2)
	@DATASET="$(DATASET)" OUTPUT_DIR="$(OUTPUT_DIR)" MAX_STEPS=2 SAVE_STEPS=2 \
		SAVE_TOTAL_LIMIT=1 GLOBAL_BATCH_SIZE=2 DATALOADER_NUM_WORKERS=0 USE_WANDB=0 \
		bash scripts/finetune_arx.sh

arx-open-loop:
	@test -n "$(DATASET)" || (echo "Usage: make arx-open-loop DATASET=/path CHECKPOINT=/path" >&2; exit 2)
	@test -n "$(CHECKPOINT)" || (echo "Usage: make arx-open-loop DATASET=/path CHECKPOINT=/path" >&2; exit 2)
	@DATASET="$(DATASET)" CHECKPOINT="$(CHECKPOINT)" bash scripts/run_arx_open_loop.sh

audit:
	@bash scripts/audit_environment.sh
