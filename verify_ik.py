"""Recompute the course metrics from the observed final positions, offline."""
import json
import math
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
SEEDS = [*range(1000, 1050), *range(42, 52)]


def validate_episode(r):
    seed = r["seed"]
    for k in ("box", "goal", "final"):
        if len(r[k]) != 3 or not all(map(math.isfinite, r[k])):
            raise ValueError(f"{seed}: invalid position {k}")
    if not (0 < r["steps"] <= 150 and math.isfinite(r["reward"])):
        raise ValueError(f"{seed}: invalid episode")
    distance = math.dist(r["goal"], r["final"])
    if not math.isclose(distance, r["error_m"], abs_tol=1e-6):
        raise ValueError(f"{seed}: inconsistent distance")
    if r["success"] != int(distance < .05):
        raise ValueError(f"{seed}: inconsistent success")
    if not math.isfinite(r["max_z_m"]) or r["grasp"] != int(r["max_z_m"] > .20):
        raise ValueError(f"{seed}: inconsistent grasp")
    if r["max_z_m"] < max(r["box"][2], r["final"][2]) - 1e-6:
        raise ValueError(f"{seed}: inconsistent peak height")


def validate(rows):
    if [r["seed"] for r in rows] != SEEDS:
        raise ValueError("Incomplete or reordered evaluation")
    starts = set()
    for r in rows:
        seed = r["seed"]
        start = tuple(r["box"] + r["goal"])
        if start in starts:
            raise ValueError(f"{seed}: repeated initial conditions")
        starts.add(start)
        validate_episode(r)
    return rows[:50], rows[50:]


def describe(rows):
    errors = [1000 * math.dist(r["goal"], r["final"]) for r in rows]
    print(f'{rows[0]["seed"]}..{rows[-1]["seed"]}  '
          f'grasp {sum(r["grasp"] for r in rows)}/{len(rows)}  '
          f'success {sum(r["success"] for r in rows)}/{len(rows)}  '
          f'mean {mean(errors):.3f} mm  median {median(errors):.3f} mm  '
          f'max {max(errors):.3f} mm')


if __name__ == "__main__":
    data = json.loads((HERE / "data" / "ik_eval.json").read_text())
    main, comparison = validate(data)
    describe(main)
    describe(comparison)
    for i in range(0, 50, 10):
        describe(main[i:i + 10])
