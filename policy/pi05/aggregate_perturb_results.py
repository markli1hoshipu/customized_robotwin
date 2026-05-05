#!/usr/bin/env python3
"""
Aggregate per-axis language perturbation eval results.

Reads _episodes.jsonl files from eval_result/ and produces a per-task,
per-axis summary of success rate and collision rate.

Usage:
    python policy/pi05/aggregate_perturb_results.py \
        --model all-80tasks-20k \
        --ckpt_setting all-80tasks-20k \
        [--eval_result_dir eval_result]
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

TASKS = [
    "close_drawer",
    "put_stapler_in_drawer",
    "put_stapler_on_book",
    "move_seal_next_to_box",
    "move_seal_onto_table",
    "move_pen_to_box",
    "pick_bottle_from_fridge",
    "put_bottle_in_basket",
    "put_bottle_in_fridge",
    "pick_fork_from_sink_ks",
    "put_bowl_in_sink_ks",
    "pick_apple_from_bowl_ks",
]

AXES = [
    "distractor_context",
    "multi_object_distraction",
    "commonsense_indirect",
    "reasoning_chain",
    "colloquial_polite",
]

SCENES = {
    "close_drawer": "office",
    "put_stapler_in_drawer": "office",
    "put_stapler_on_book": "office",
    "move_seal_next_to_box": "study",
    "move_seal_onto_table": "study",
    "move_pen_to_box": "study",
    "pick_bottle_from_fridge": "kitchenl",
    "put_bottle_in_basket": "kitchenl",
    "put_bottle_in_fridge": "kitchenl",
    "pick_fork_from_sink_ks": "kitchens",
    "put_bowl_in_sink_ks": "kitchens",
    "pick_apple_from_bowl_ks": "kitchens",
}


def find_episode_logs(eval_result_dir, task, policy_name, ckpt_setting, axis, condition):
    """Find all _episodes.jsonl files for a given (task, axis, condition)."""
    config_prefix = f"bench_perturb_{SCENES[task]}_{axis}_{condition}"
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
            for ts_dir in ckpt_dir.iterdir():
                ep_log = ts_dir / "_episodes.jsonl"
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
        return {"n": 0, "sr": None, "collision_rate": None}
    n = len(episodes)
    successes = sum(1 for e in episodes if e.get("success", False))
    sr = successes / n
    collision_eps = [e for e in episodes if "collision_metrics" in e]
    if collision_eps:
        collisions = sum(1 for e in collision_eps if e["collision_metrics"].get("is_collision", False))
        collision_rate = collisions / len(collision_eps)
    else:
        collision_rate = None
    return {"n": n, "sr": round(sr * 100, 1), "collision_rate": round(collision_rate * 100, 1) if collision_rate is not None else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all-80tasks-20k")
    parser.add_argument("--ckpt_setting", default="all-80tasks-20k")
    parser.add_argument("--policy_name", default="pi05")
    parser.add_argument("--eval_result_dir", default="eval_result")
    args = parser.parse_args()

    results = {}

    for task in TASKS:
        results[task] = {}
        for axis in AXES:
            # Clean condition
            clean_logs = find_episode_logs(
                args.eval_result_dir, task, args.policy_name, args.ckpt_setting, axis, "clean"
            )
            clean_eps = load_episodes(clean_logs)

            # Cluttered condition (all densities d6-d15)
            cluttered_eps = []
            for d in range(6, 16):
                d_logs = find_episode_logs(
                    args.eval_result_dir, task, args.policy_name, args.ckpt_setting, axis, f"d{d}"
                )
                cluttered_eps.extend(load_episodes(d_logs))

            results[task][axis] = {
                "clean": compute_stats(clean_eps),
                "cluttered": compute_stats(cluttered_eps),
            }

    # Print table
    print(f"\n{'='*100}")
    print(f"Per-axis language perturbation results | model={args.model} | ckpt={args.ckpt_setting}")
    print(f"{'='*100}")

    header = f"{'Task':<30} {'Axis':<28} {'Clean SR':>9} {'Clean Coll':>11} {'Clut SR':>9} {'Clut Coll':>10} {'N_cl':>5} {'N_ct':>5}"
    print(header)
    print("-" * 100)

    for task in TASKS:
        for i, axis in enumerate(AXES):
            s = results[task][axis]
            cl = s["clean"]
            ct = s["cluttered"]
            task_label = task if i == 0 else ""
            sr_cl = f"{cl['sr']}%" if cl["sr"] is not None else "N/A"
            coll_cl = f"{cl['collision_rate']}%" if cl["collision_rate"] is not None else "N/A"
            sr_ct = f"{ct['sr']}%" if ct["sr"] is not None else "N/A"
            coll_ct = f"{ct['collision_rate']}%" if ct["collision_rate"] is not None else "N/A"
            print(f"{task_label:<30} {axis:<28} {sr_cl:>9} {coll_cl:>11} {sr_ct:>9} {coll_ct:>10} {cl['n']:>5} {ct['n']:>5}")
        print()

    # Per-axis aggregate across all tasks
    print(f"\n{'='*100}")
    print("Per-axis aggregate (all 12 tasks)")
    print("-" * 100)
    print(f"{'Axis':<28} {'Clean SR':>9} {'Clean Coll':>11} {'Clut SR':>9} {'Clut Coll':>10}")
    print("-" * 100)
    for axis in AXES:
        all_clean = []
        all_clut = []
        for task in TASKS:
            s = results[task][axis]
            cl_logs = find_episode_logs(args.eval_result_dir, task, args.policy_name, args.ckpt_setting, axis, "clean")
            all_clean.extend(load_episodes(cl_logs))
            for d in range(6, 16):
                d_logs = find_episode_logs(args.eval_result_dir, task, args.policy_name, args.ckpt_setting, axis, f"d{d}")
                all_clut.extend(load_episodes(d_logs))
        cl_stats = compute_stats(all_clean)
        ct_stats = compute_stats(all_clut)
        sr_cl = f"{cl_stats['sr']}%" if cl_stats["sr"] is not None else "N/A"
        coll_cl = f"{cl_stats['collision_rate']}%" if cl_stats["collision_rate"] is not None else "N/A"
        sr_ct = f"{ct_stats['sr']}%" if ct_stats["sr"] is not None else "N/A"
        coll_ct = f"{ct_stats['collision_rate']}%" if ct_stats["collision_rate"] is not None else "N/A"
        print(f"{axis:<28} {sr_cl:>9} {coll_cl:>11} {sr_ct:>9} {coll_ct:>10}")

    # Save JSON summary
    out_path = f"perturb_results_{args.model}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
