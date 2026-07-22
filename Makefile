SHELL := /usr/bin/env bash

.PHONY: help preflight hf-login verify-data setup replay-smoke open-loop server client \
	setup-libero setup-simplerenv simplerenv-server simplerenv-client \
	isaaclab-mimic-smoke arx-stats validate-arx audit

help:
	@echo "GR00T N1.7 local workflow"
	@echo "  make preflight       Check GPU, disk, Hugging Face access and dependencies"
	@echo "  make hf-login        Log in using the HF_HOME configured in .env"
	@echo "  make verify-data     Validate the official LFS demo data without loading a model"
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
	@echo "  make audit           Print a compact, non-mutating environment audit"

preflight:
	@bash scripts/preflight.sh

hf-login:
	@bash scripts/hf_login.sh

verify-data:
	@bash scripts/verify_official_data.sh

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

audit:
	@bash scripts/audit_environment.sh
