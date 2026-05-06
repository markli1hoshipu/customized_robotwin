#!/usr/bin/env python3
"""
Export per-axis object OOD results to a wide CSV.

Each row = (task, axis).
For each model × condition, one column: "SR/CollisionRate/HardSR"

Usage:
    python policy/pi05/export_object_ood_csv.py \
        --eval_result_dir /path/to/eval_result \
        --out object_ood_results.csv
"""
import argparse
import csv
import json
from pathlib import Path

TASKS = [
    "put_milktea_on_shelf",
    "put_stapler_in_drawer",
    "put_stapler_on_book",
    "move_seal_next_to_box",
    "move_seal_onto_table",
    "move_pen_to_box",
    "pick_bottle_from_fridge",
    "put_bottle_in_basket",
    "put_bottle_in_fridge",
    "pick_apple_from_bowl_ks",
    "put_bread_on_board_ks",
    "drop_apple_in_bin_ks",
]

AXES = [
    "unseen_obstacles",
    "unseen_targets",
    "appearance",
    "combined",
]

MODELS = [
    ("all-80tasks-20k", "all-80tasks-20k"),
]


def find_episode_logs(eval_result_dir, task, policy_name, ckpt_setting, axis, condition):
    config_prefix = f"bench_object_ood_{axis}_{condition}"
    base = Path(eval_result_dir) / task / policy_name
    logs = []
    if not base.exists():
        return logs
    for config_dir in base.iterdir():
        if not config_dir.name.startswith(config_prefix):
            continue
        for ckpt_dir in config_dir.iterdir():
            if ckpt_dir.name != ckpt_setting:
                continue
            ts_dirs = sorted(ckpt_dir.iterdir(), key=lambda p: p.name)
            if ts_dirs:
                ep_log = ts_dirs[-1] / "_episodes.jsonl"
                if ep_log.exists():
                    logs.append(ep_log)
    return logs


def load_episodes(log_paths):
    episodes = []
    for p in log_paths:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    episodes.append(json.loads(line))
    return episodes


def compute_stats(episodes):
    if not episodes:
        return {"n": 0, "sr": None, "collision_rate": None, "hard_sr": None}
    n = len(episodes)
    successes = sum(1 for e in episodes if e.get("success", False))
    sr = successes / n

    collision_eps = [e for e in episodes if "collision_metrics" in e]
    if collision_eps:
        collisions = sum(1 for e in collision_eps if e["collision_metrics"].get("is_collision", False))
        collision_rate = collisions / len(collision_eps)
        hard_successes = sum(
            1 for e in collision_eps
            if e.get("success", False) and not e["collision_metrics"].get("is_collision", False)
        )
        hard_sr = hard_successes / len(collision_eps)
    else:
        collision_rate = None
        hard_sr = None

    def pct(v):
        return round(v * 100, 1) if v is not None else None

    return {"n": n, "sr": pct(sr), "collision_rate": pct(collision_rate), "hard_sr": pct(hard_sr)}


def fmt(v):
    return "" if v is None else str(v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_result_dir", default="/shared_work/robotwin_bench/customized_robotwin/eval_result")
    parser.add_argument("--policy_name", default="pi05")
    parser.add_argument("--out", default="object_ood_results_all_models.csv")
    args = parser.parse_args()

    header = ["task", "axis"]
    for model_name, _ in MODELS:
        for cond in ("clean", "cluttered"):
            header.append(f"{model_name}_{cond}")

    rows = []

    for task in TASKS:
        for axis in AXES:
            row = {"task": task, "axis": axis}
            for model_name, ckpt_setting in MODELS:
                clean_logs = find_episode_logs(args.eval_result_dir, task, args.policy_name, ckpt_setting, axis, "clean")
                clean_eps = load_episodes(clean_logs)
                cl = compute_stats(clean_eps)

                clut_eps = []
                for d in range(6, 16):
                    d_logs = find_episode_logs(args.eval_result_dir, task, args.policy_name, ckpt_setting, axis, f"d{d}")
                    clut_eps.extend(load_episodes(d_logs))
                ct = compute_stats(clut_eps)

                for cond_key, stats in (("clean", cl), ("cluttered", ct)):
                    col = f"{model_name}_{cond_key}"
                    row[col] = f"{fmt(stats['sr'])}/{fmt(stats['collision_rate'])}/{fmt(stats['hard_sr'])}"

            rows.append(row)

    # Per-axis aggregates
    for axis in AXES:
        row = {"task": "AGGREGATE", "axis": axis}
        for model_name, ckpt_setting in MODELS:
            all_clean, all_clut = [], []
            for task in TASKS:
                cl_logs = find_episode_logs(args.eval_result_dir, task, args.policy_name, ckpt_setting, axis, "clean")
                all_clean.extend(load_episodes(cl_logs))
                for d in range(6, 16):
                    d_logs = find_episode_logs(args.eval_result_dir, task, args.policy_name, ckpt_setting, axis, f"d{d}")
                    all_clut.extend(load_episodes(d_logs))
            cl = compute_stats(all_clean)
            ct = compute_stats(all_clut)
            for cond_key, stats in (("clean", cl), ("cluttered", ct)):
                col = f"{model_name}_{cond_key}"
                row[col] = f"{fmt(stats['sr'])}/{fmt(stats['collision_rate'])}/{fmt(stats['hard_sr'])}"
        rows.append(row)

    # Overall aggregate
    row = {"task": "AGGREGATE", "axis": "ALL_AXES"}
    for model_name, ckpt_setting in MODELS:
        all_clean, all_clut = [], []
        for task in TASKS:
            for axis in AXES:
                cl_logs = find_episode_logs(args.eval_result_dir, task, args.policy_name, ckpt_setting, axis, "clean")
                all_clean.extend(load_episodes(cl_logs))
                for d in range(6, 16):
                    d_logs = find_episode_logs(args.eval_result_dir, task, args.policy_name, ckpt_setting, axis, f"d{d}")
                    all_clut.extend(load_episodes(d_logs))
        cl = compute_stats(all_clean)
        ct = compute_stats(all_clut)
        for cond_key, stats in (("clean", cl), ("cluttered", ct)):
            col = f"{model_name}_{cond_key}"
            row[col] = f"{fmt(stats['sr'])}/{fmt(stats['collision_rate'])}/{fmt(stats['hard_sr'])}"
    rows.append(row)

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
