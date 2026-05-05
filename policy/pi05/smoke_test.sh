#!/bin/bash
# Smoke-test pi05 dual-env eval: 1 episode of put_mouse_on_pad on office_clean.
set -eo pipefail

# /home/user does not exist on cluster nodes. Redirect HOME so libraries that
# write caches under $HOME (warp/curobo, openpi, matplotlib, etc.) succeed.
export HOME="/shared_work/cluster_home"
mkdir -p "$HOME"
export WARP_CACHE_PATH="$HOME/.cache/warp"
export MPLCONFIGDIR="$HOME/.config/matplotlib"
export OPENPI_DATA_HOME="$HOME/.cache/openpi"
export HF_HOME="$HOME/.cache/huggingface"
mkdir -p "$WARP_CACHE_PATH" "$MPLCONFIGDIR" "$OPENPI_DATA_HOME" "$HF_HOME"

# Conda activate scripts use unbound variables; disable -u around them.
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
export EVAL_TEST_NUM=1
export PYTHONUNBUFFERED=1

cd policy/pi05
bash eval_double_env.sh \
    close_drawer \
    bench_demo_office_clean \
    pi05_aloha_full_base \
    all-80tasks-20k \
    20000 \
    0 \
    1:0
