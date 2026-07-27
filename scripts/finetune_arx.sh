#!/usr/bin/env bash

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ensure_repo
ensure_venv
ensure_inference_ready
require_command nvidia-smi

dataset="${DATASET:-}"
[[ -n "$dataset" ]] || die "Set DATASET=/absolute/path/to/arx_lerobot_dataset"
dataset="$(realpath "$dataset")"
[[ -d "$dataset/meta" ]] || die "Dataset meta directory not found: $dataset/meta"

num_gpus="${NUM_GPUS:-1}"
global_batch_size="${GLOBAL_BATCH_SIZE:-32}"
max_steps="${MAX_STEPS:-10000}"
save_steps="${SAVE_STEPS:-1000}"
save_total_limit="${SAVE_TOTAL_LIMIT:-5}"
dataloader_num_workers="${DATALOADER_NUM_WORKERS:-4}"
gradient_accumulation_steps="${GRADIENT_ACCUMULATION_STEPS:-1}"
learning_rate="${LEARNING_RATE:-1e-4}"
master_port="${MASTER_PORT:-29500}"
resume="${RESUME:-0}"
use_wandb="${USE_WANDB:-0}"
base_model_path="${BASE_MODEL_PATH:-$GR00T_MODEL_ID}"
output_dir="${OUTPUT_DIR:-$ARX_CHECKPOINT_ROOT/arx-r5}"

for entry in \
    "NUM_GPUS:$num_gpus" \
    "GLOBAL_BATCH_SIZE:$global_batch_size" \
    "MAX_STEPS:$max_steps" \
    "SAVE_STEPS:$save_steps" \
    "SAVE_TOTAL_LIMIT:$save_total_limit" \
    "DATALOADER_NUM_WORKERS:$dataloader_num_workers" \
    "GRADIENT_ACCUMULATION_STEPS:$gradient_accumulation_steps"; do
    label="${entry%%:*}"
    value="${entry#*:}"
    [[ "$value" =~ ^[0-9]+$ ]] || die "$label must be a non-negative integer, got: $value"
done
(( num_gpus >= 1 )) || die "NUM_GPUS must be at least 1"
(( global_batch_size >= 1 )) || die "GLOBAL_BATCH_SIZE must be at least 1"
(( global_batch_size % num_gpus == 0 )) || die \
    "GLOBAL_BATCH_SIZE=$global_batch_size must be divisible by NUM_GPUS=$num_gpus"
(( max_steps >= 1 )) || die "MAX_STEPS must be at least 1"
(( save_steps >= 1 )) || die "SAVE_STEPS must be at least 1"
(( gradient_accumulation_steps >= 1 )) || die \
    "GRADIENT_ACCUMULATION_STEPS must be at least 1"
[[ "$resume" =~ ^[01]$ ]] || die "RESUME must be 0 or 1"
[[ "$use_wandb" =~ ^[01]$ ]] || die "USE_WANDB must be 0 or 1"

IFS=',' read -r -a visible_gpus <<< "$CUDA_VISIBLE_DEVICES"
(( ${#visible_gpus[@]} == num_gpus )) || die \
    "CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES' exposes ${#visible_gpus[@]} GPU(s), but NUM_GPUS=$num_gpus"

output_dir="$(realpath -m "$output_dir")"
if [[ "$resume" == "1" ]]; then
    compgen -G "$output_dir/checkpoint-*" >/dev/null || die \
        "RESUME=1 but no checkpoint-* directory exists in $output_dir"
elif [[ -d "$output_dir" && -n "$(find "$output_dir" -mindepth 1 -print -quit)" ]]; then
    die "Output directory is not empty: $output_dir. Choose OUTPUT_DIR or set RESUME=1"
fi

echo "ARX-R5 GR00T N1.7 fine-tune"
echo "  dataset:            $dataset"
echo "  base model:         $base_model_path"
echo "  output:             $output_dir"
echo "  visible GPUs:       $CUDA_VISIBLE_DEVICES"
echo "  workers / GPUs:     $dataloader_num_workers / $num_gpus"
echo "  global batch:       $global_batch_size"
echo "  gradient accum:     $gradient_accumulation_steps"
echo "  optimizer steps:    $max_steps"
echo "  save interval:      $save_steps"
echo "  resume / W&B:       $resume / $use_wandb"

echo "Running the complete ARX data intake gate ..."
DATASET="$dataset" bash "$WORKSPACE_ROOT/scripts/prepare_arx_dataset.sh"

mkdir -p "$(dirname "$output_dir")"

train_args=(
    gr00t/experiment/launch_finetune.py
    --base-model-path "$base_model_path"
    --dataset-path "$dataset"
    --embodiment-tag NEW_EMBODIMENT
    --modality-config-path "$WORKSPACE_ROOT/configs/arx_r5/arx_r5_config.py"
    --num-gpus "$num_gpus"
    --output-dir "$output_dir"
    --save-steps "$save_steps"
    --save-total-limit "$save_total_limit"
    --max-steps "$max_steps"
    --global-batch-size "$global_batch_size"
    --gradient-accumulation-steps "$gradient_accumulation_steps"
    --learning-rate "$learning_rate"
    --dataloader-num-workers "$dataloader_num_workers"
    --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08
)

if [[ "$resume" == "1" ]]; then
    train_args+=(--resume-from-checkpoint)
fi
if [[ "$use_wandb" == "1" ]]; then
    train_args+=(--use-wandb)
fi

if (( num_gpus == 1 )); then
    launcher=(python)
else
    launcher=(torchrun --nproc-per-node "$num_gpus" --master-port "$master_port")
fi

cd "$GR00T_DIR"
run_uv "${launcher[@]}" "${train_args[@]}" "$@"
