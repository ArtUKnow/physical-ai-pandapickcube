"""Evaluate all five checkpoints with a timed handover to the IK controller."""
import json
from pathlib import Path
import sys

import inference as sim
import jax
import numpy as np
from ik_benchmark import Solver, IKPolicy, schedule

PPO_STEPS = 12


class Handover:
    def __init__(self, ppo, solver):
        self.ppo = ppo
        self.ik = IKPolicy(solver)
        self.prefix = []

    def __call__(self, batch):
        # Compute the nominal plan at reset. PPO drives all eight axes first.
        nominal = self.ik(batch)
        if self.ik.i <= PPO_STEPS:
            act = self.ppo(batch)
            self.prefix.append(act.detach().clip(-1, 1).cpu().numpy().reshape(-1).tolist())
            return act
        return nominal


class Replan(Handover):
    def __call__(self, batch):
        # Observe again after withdrawal, before lowering the hand.
        if self.ik.i == 36:
            obs = batch['state'].detach().cpu().numpy().reshape(-1).astype(float)
            self.ik.path = schedule(self.ik.solver, obs[9:12], self.ik.goal)
        return super().__call__(batch)


def evaluate(names, controller=Handover, output='handover.json'):
    cfg = sim.registry.get_default_config(sim.ENV_NAME)
    cfg.sim_dt = .0025
    env = sim.registry.load(sim.ENV_NAME, config=cfg)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    solver = Solver(env.mj_model)
    rows = []
    for name in names:
        idx = 499 if name == 'max_iters_500' else 1000
        model = Path('logs', name, f'model_{idx}.pt')
        runner = sim.build_runner(str(model), 'cuda:0')
        ppo = runner.get_inference_policy(device='cuda:0')
        for seed in range(42, 52):
            policy = controller(ppo, solver)
            traj, total, grasp, ok, d = sim.rollout_single_episode(
                env, policy, jax.random.PRNGKey(seed), cfg.episode_length,
                isinstance(env.observation_size, dict), reset, step)
            rows.append(dict(trial=name, checkpoint=idx, seed=seed, steps=len(traj)-1,
                             box=np.asarray(sim._box_pos(traj[0])).tolist(),
                             goal=np.asarray(sim._target_pos(traj[0])).tolist(),
                             final=np.asarray(sim._box_pos(traj[-1])).tolist(),
                             prefix=policy.prefix,
                             box_at_36=np.asarray(sim._box_pos(traj[36])).tolist(),
                             joints_at_switch=np.asarray(traj[PPO_STEPS].data.qpos[:7]).tolist(),
                             max_z_m=max(float(sim._cube_z(s)) for s in traj),
                             reward=float(total), grasp=int(grasp), success=int(ok),
                             error_m=float(d)))
            Path(output).write_text(json.dumps(rows, allow_nan=False))
        print(name, sum(r['success'] for r in rows[-10:]), '/ 10', flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--replan']:
        evaluate(sys.argv[2:], Replan, 'replan.json')
    else:
        evaluate(sys.argv[1:])
