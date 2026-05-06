#!/bin/bash
# Slurm job array for object OOD eval.
# 96 jobs: 12 tasks × 4 axes × 2 conditions (clean + cluttered).
# Uses seen language (instruction_bank.json) via config.
#
# Usage:
#   sbatch --array=0-95 policy/pi05/slurm_object_ood_sweep.sh
#
# Optional overrides:
#   MODEL_NAME   (default: all-80tasks-20k)
#   CHECKPOINT   (default: 20000)
#   SERVER_GPU   (default: 1)
#   CLIENT_GPU   (default: 0)

#SBATCH --job-name=pi05_object_ood
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/shared_work/robotwin_bench/customized_robotwin/policy/pi05/logs/object_ood_%A_%a.log

set -euo pipefail
mkdir -p /shared_work/robotwin_bench/customized_robotwin/policy/pi05/logs

# ---- Job matrix ----
TASKS=(
    put_milktea_on_shelf    # office
    put_stapler_in_drawer   # office
    put_stapler_on_book     # office
    move_seal_next_to_box   # study
    move_seal_onto_table    # study
    move_pen_to_box         # study
    pick_bottle_from_fridge # kitchenl
    put_bottle_in_basket    # kitchenl
    put_bottle_in_fridge    # kitchenl
    pick_apple_from_bowl_ks # kitchens
    put_bread_on_board_ks   # kitchens
    drop_apple_in_bin_ks    # kitchens
)

AXES=(
    unseen_obstacles
    unseen_targets
    appearance
    combined
)

# 2 conditions: 0=clean, 1=cluttered
N_TASKS=12
N_AXES=4
N_COND=2

ARRAY_ID=${SLURM_ARRAY_TASK_ID:-0}
TASK_IDX=$(( ARRAY_ID / (N_AXES * N_COND) ))
REMAINDER=$(( ARRAY_ID % (N_AXES * N_COND) ))
AXIS_IDX=$(( REMAINDER / N_COND ))
COND_IDX=$(( REMAINDER % N_COND ))

TASK_NAME="${TASKS[$TASK_IDX]}"
AXIS="${AXES[$AXIS_IDX]}"

MODEL_NAME="${MODEL_NAME:-all-80tasks-20k}"
CHECKPOINT="${CHECKPOINT:-20000}"
SERVER_GPU="${SERVER_GPU:-1}"
CLIENT_GPU="${CLIENT_GPU:-0}"

echo "Job ${ARRAY_ID}: task=${TASK_NAME} axis=${AXIS} cond=${COND_IDX}"

# ---- Environment setup ----
export HOME="/shared_work/cluster_home"
mkdir -p "$HOME"
export WARP_CACHE_PATH="$HOME/.cache/warp"
export MPLCONFIGDIR="$HOME/.config/matplotlib"
export OPENPI_DATA_HOME="$HOME/.cache/openpi"
export HF_HOME="$HOME/.cache/huggingface"
mkdir -p "$WARP_CACHE_PATH" "$MPLCONFIGDIR" "$OPENPI_DATA_HOME" "$HF_HOME"

set +u
if [ -d /shared_work/miniforge3 ]; then
    source /shared_work/miniforge3/bin/activate RoboTwin
else
    source /shared_work/miniconda3/bin/activate RoboTwin
fi
set -u

cd /shared_work/robotwin_bench/customized_robotwin
source set_env.sh
export BENCH_ROOT="/shared_work/robotwin_bench/benchmark"
export ROBOTWIN_BENCH_TASK="bench"
export PYTHONUNBUFFERED=1

# ---- Run eval ----
cd policy/pi05

if [ "${COND_IDX}" -eq 0 ]; then
    # Clean: 10 eps, obstacle_density=0
    TASK_CONFIG="bench_object_ood_${AXIS}_clean"
    export EVAL_TEST_NUM=10
    bash eval_double_env.sh \
        "${TASK_NAME}" \
        "${TASK_CONFIG}" \
        pi05_aloha_full_base \
        "${MODEL_NAME}" \
        "${CHECKPOINT}" \
        0 \
        "${SERVER_GPU}:${CLIENT_GPU}"
else
    # Cluttered: 1 ep × 10 densities (d6-d15)
    export EVAL_TEST_NUM=1
    for DENSITY in 6 7 8 9 10 11 12 13 14 15; do
        TASK_CONFIG="bench_object_ood_${AXIS}_d${DENSITY}"
        echo "  Running density=${DENSITY}"
        bash eval_double_env.sh \
            "${TASK_NAME}" \
            "${TASK_CONFIG}" \
            pi05_aloha_full_base \
            "${MODEL_NAME}" \
            "${CHECKPOINT}" \
            0 \
            "${SERVER_GPU}:${CLIENT_GPU}"
    done
fi

echo "Done: task=${TASK_NAME} axis=${AXIS} cond=${COND_IDX}"
