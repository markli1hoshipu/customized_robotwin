#!/bin/bash
# Slurm job array for per-axis language perturbation eval.
# 120 jobs: 12 tasks × 5 axes × 2 conditions (clean + cluttered).
# Each job runs one (task, axis, condition) combination.
#
# Usage:
#   sbatch --array=0-119 policy/pi05/slurm_perturb_sweep.sh
#
# Optional overrides via env vars:
#   MODEL_NAME   (default: all-80tasks-20k)
#   CHECKPOINT   (default: 20000)
#   SERVER_GPU   (default: 1)
#   CLIENT_GPU   (default: 0)

#SBATCH --job-name=pi05_perturb
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/shared_work/robotwin_bench/customized_robotwin/policy/pi05/logs/perturb_%A_%a.log

set -euo pipefail
mkdir -p /shared_work/robotwin_bench/customized_robotwin/policy/pi05/logs

# ---- Job matrix ----
TASKS=(
    close_drawer          # office
    put_stapler_in_drawer # office
    put_stapler_on_book   # office
    move_seal_next_to_box # study
    move_seal_onto_table  # study
    move_pen_to_box       # study
    pick_bottle_from_fridge # kitchenl
    put_bottle_in_basket    # kitchenl
    put_bottle_in_fridge    # kitchenl
    pick_fork_from_sink_ks  # kitchens
    put_bowl_in_sink_ks     # kitchens
    pick_apple_from_bowl_ks # kitchens
)

TASK_SCENES=(
    office office office
    study study study
    kitchenl kitchenl kitchenl
    kitchens kitchens kitchens
)

AXES=(
    distractor_context
    multi_object_distraction
    commonsense_indirect
    reasoning_chain
    colloquial_polite
)

# 2 conditions: 0=clean, 1=cluttered
N_TASKS=12
N_AXES=5
N_COND=2

ARRAY_ID=${SLURM_ARRAY_TASK_ID:-0}
TASK_IDX=$(( ARRAY_ID / (N_AXES * N_COND) ))
REMAINDER=$(( ARRAY_ID % (N_AXES * N_COND) ))
AXIS_IDX=$(( REMAINDER / N_COND ))
COND_IDX=$(( REMAINDER % N_COND ))

TASK_NAME="${TASKS[$TASK_IDX]}"
SCENE="${TASK_SCENES[$TASK_IDX]}"
AXIS="${AXES[$AXIS_IDX]}"

MODEL_NAME="${MODEL_NAME:-all-80tasks-20k}"
CHECKPOINT="${CHECKPOINT:-20000}"
SERVER_GPU="${SERVER_GPU:-1}"
CLIENT_GPU="${CLIENT_GPU:-0}"

echo "Job ${ARRAY_ID}: task=${TASK_NAME} scene=${SCENE} axis=${AXIS} cond=${COND_IDX}"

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
    TASK_CONFIG="bench_perturb_${SCENE}_${AXIS}_clean"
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
    # Cluttered: 1 ep × 10 densities (d6-d15), run sequentially
    export EVAL_TEST_NUM=1
    for DENSITY in 6 7 8 9 10 11 12 13 14 15; do
        TASK_CONFIG="bench_perturb_${SCENE}_${AXIS}_d${DENSITY}"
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
