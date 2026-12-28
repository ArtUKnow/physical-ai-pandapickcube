"""Headless evaluation with the course implementation of a single episode."""
import json
from pathlib import Path
import sys

from settings import BY_NAME, EPISODES, SIM_DT, THRESHOLD_M


def evaluate(name: str):
    sys.path.insert(0, str(Path.cwd()))
    import jax
    import inference as sim

    folder = Path("logs") / name
    check = max(folder.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if check.stem != f"model_{BY_NAME[name].iterations - 1}":
        raise RuntimeError(f"Training incomplete: {check}")
    runner = sim.build_runner(str(check), "cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")
    config = sim.registry.get_default_config(sim.ENV_NAME)
    config.sim_dt = SIM_DT
    env = sim.registry.load(sim.ENV_NAME, config=config)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    rows = []
    for seed in EPISODES:
        _, reward, grasp, ok, distance = sim.rollout_single_episode(
            env, policy, jax.random.PRNGKey(seed), config.episode_length,
            isinstance(env.observation_size, dict), reset, step,
        )
        if bool(ok) != (float(distance) < THRESHOLD_M):
            raise ValueError(f"Inconsistent SR for seed {seed}")
        row = dict(seed=seed, grasp=int(grasp), success=int(ok),
                   error_m=round(float(distance), 7), reward=round(float(reward), 4))
        rows.append(row)
        print(row, flush=True)
    (folder / "eval.json").write_text(json.dumps(rows, indent=2))
    print(name, "SR", sum(r["success"] for r in rows), "/10")


if __name__ == "__main__":
    evaluate(sys.argv[1])
