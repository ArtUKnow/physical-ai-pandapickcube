"""Validate per-episode records and extract final training metrics from the logs."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean

from settings import EPISODES, THRESHOLD_M, TRIALS


def measure(rows):
    if [r["seed"] for r in rows] != list(EPISODES):
        raise ValueError("Expected seeds 42–51 exactly once in order")
    for row in rows:
        err = row["error_m"]
        if not math.isfinite(err) or err < 0 or not math.isfinite(row["reward"]):
            raise ValueError(f"Invalid rollout: {row}")
        if row["grasp"] not in (0, 1) or row["success"] != int(err < THRESHOLD_M):
            raise ValueError(f"Check success or grasp flag: {row}")
    return {
        "sr_k": sum(r["success"] for r in rows),
        "grasps": sum(r["grasp"] for r in rows),
        "mean_error_cm": round(100 * mean(r["error_m"] for r in rows), 3),
    }


def read_log(raw, count):
    if "Traceback (most recent call last)" in raw:
        raise ValueError("Aborted run")
    parts = re.split(r"Learning iteration\s+(\d+)/\d+", raw)
    if list(map(int, parts[1::2])) != list(range(count)):
        raise ValueError("Incomplete iteration log")
    rewards = {}
    for i, body in enumerate(parts[2::2]):
        match = re.search(r"Mean reward:\s*(\S+)", body)
        if match:
            value = float(match[1])
            if not math.isfinite(value):
                raise ValueError(f"Invalid reward on iteration {i}")
            rewards[i] = value
    elapsed = re.search(r"Обучение завершено за (\d+) с", raw)
    if count - 1 not in rewards or elapsed is None:
        raise ValueError("Missing final reward or elapsed time")
    return rewards, int(elapsed[1])


def export(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(work, dest):
    summary, curves, episodes = [], [], []
    for trial in TRIALS:
        name = trial.name
        rows = json.loads((work / "logs" / name / "eval.json").read_text())
        metrics = measure(rows)
        history, seconds = read_log((work / f"{name}.log").read_text(), trial.iterations)
        episodes.extend(dict(trial=name, **row) for row in rows)
        curves.extend(dict(trial=name, iteration=i, mean_reward=v) for i, v in history.items())
        reward = history[trial.iterations - 1]
        entry = dict(trial=name, mean_reward=reward, **metrics, seconds=seconds)
        summary.append(entry)
        entry["delta_reward"] = round(reward - summary[0]["mean_reward"], 2)
        entry["delta_sr_pp"] = 10 * (entry["sr_k"] - summary[0]["sr_k"])
    dest.mkdir(exist_ok=True, parents=True)
    for filename, rows in [("episodes", episodes), ("summary", summary), ("curves", curves)]:
        export(dest / f"{filename}.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--work", type=Path, default=Path("ap-physicalai-1"))
    cli.add_argument("--out", type=Path, default=Path("results"))
    args = cli.parse_args()
    summarize(args.work, args.out)
