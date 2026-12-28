"""PandaPickCube: inverse kinematics reference policy, evaluated via course inference."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class Solver:
    def __init__(self, model):
        self.model = model
        self.data = d = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, d, model.key('home').id)
        self.init = d.qpos[:7].copy()
        self.init[-1] += np.pi / 2
        self.kp = model.actuator_gainprm[:7, 0]
        self.lo, self.hi = model.actuator_ctrlrange[:7].T
        self.site = model.site('gripper').id

    def solve(self, point, tilt=0., guess=None):
        # Only the kinematic scratch state changes. Never edit the rollout.
        d = self.data
        target = Rotation.from_euler('y', -tilt).as_matrix() @ np.diag([1., -1., -1.])
        start = self.init if guess is None else guess

        def residual(q):
            d.qpos[:7] = q
            mj.mj_fwdPosition(self.model, d)
            rotation = d.site_xmat[self.site].reshape(3, 3)
            return np.r_[d.site_xpos[self.site] - point,
                         (rotation - target).ravel() * .16, (q - start) * .010]

        ans = least_squares(residual, start, bounds=(self.lo+.004, self.hi-.004),
                            ftol=1e-6, gtol=1e-8, max_nfev=16)
        d.qpos[:7] = ans.x
        mj.mj_forward(self.model, d)
        return ans.x, ans.x + d.qfrc_bias[:7] / self.kp


def tilt(point):
    x, y, z = point
    return np.clip((np.hypot(x, y) - .68) * 4. - z * .5, 0., .91)


def schedule(solver, box, target):
    g = box + [0., 0., .004]
    angle = tilt(g)
    q, above = solver.solve(g + [0, 0, .074], angle)
    _, pick = solver.solve(g, angle, q)
    _, lift = solver.solve(g + [0, 0, .15], angle, q)
    _, carry = solver.solve(target + [0, 0, .011], tilt(target))
    path = np.empty((150, 8))
    path[:48, :7] = above
    path[48:80, :7] = pick
    path[80:98, :7] = lift
    path[98:, :7] = carry
    path[:71, 7] = .04
    path[71:, 7] = 0.
    return path


class IKPolicy:
    def __init__(self, solver):
        self.i = 0
        self.solver = solver

    def __call__(self, batch):
        import torch
        state = batch['state']
        obs = state.detach().cpu().numpy().reshape(-1).astype(float)
        if self.i == 0:
            self.box = obs[9:12]
            self.goal = obs[31:34] + obs[46:49] + obs[49:52]
            self.path = schedule(self.solver, self.box, self.goal)
        ctrl = obs[:8] + obs[-8:]
        action = np.clip((self.path[self.i] - ctrl) / .04, -1., 1.)
        self.i += 1
        return torch.as_tensor(action, dtype=state.dtype, device=state.device)


def main():
    import inference as sim
    import jax
    cfg = sim.registry.get_default_config(sim.ENV_NAME)
    cfg.sim_dt = .0025
    env = sim.registry.load(sim.ENV_NAME, config=cfg)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    solver = Solver(env.mj_model)
    rows = []
    for seed in [*range(1000, 1050), *range(42, 52)]:
        policy = IKPolicy(solver)
        traj, total, grasp, ok, d = sim.rollout_single_episode(
            env, policy, jax.random.PRNGKey(seed), cfg.episode_length,
            isinstance(env.observation_size, dict), reset, step)
        start = np.asarray(sim._box_pos(traj[0]))
        target = np.asarray(sim._target_pos(traj[0]))
        np.testing.assert_allclose(start, policy.box, atol=1e-5)
        np.testing.assert_allclose(target, policy.goal, atol=1e-5)
        final = np.asarray(sim._box_pos(traj[-1]))
        rows.append(dict(seed=seed, steps=len(traj)-1, box=start.tolist(),
                         goal=target.tolist(), final=final.tolist(),
                         max_z_m=max(float(sim._cube_z(s)) for s in traj),
                         reward=float(total), grasp=int(grasp), success=int(ok),
                         error_m=float(d)))
        if seed in (1000, 1001, 1002):
            np.savez_compressed(f'ik_motion_{seed}.npz', target=target,
                                qpos=np.stack([np.asarray(s.data.qpos) for s in traj]))
        Path('ik_eval.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
        if len(rows) == 1 or len(rows) % 10 == 0:
            print(seed, 'success', sum(r['success'] for r in rows), '/', len(rows),
                  'last distance', round(float(d), 5), flush=True)


if __name__ == '__main__':
    main()
