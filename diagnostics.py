from pathlib import Path
import json, sys, math
import inference as sim
import jax, torch
import numpy as np

cfg = sim.registry.get_default_config(sim.ENV_NAME)
cfg.sim_dt = .0025
env = sim.registry.load(sim.ENV_NAME, config=cfg)
reset, step = jax.jit(env.reset), jax.jit(env.step)
traces = []

def check_model(name, index):
    p = Path('logs',name,f'model_{index}.pt')
    runner = sim.build_runner(str(p),'cuda:0')
    policy = runner.get_inference_policy(device='cuda:0')
    cases = []
    for key in range(42,52):
        traj, total, grasp, ok, d = sim.rollout_single_episode(
              env,policy,jax.random.PRNGKey(key),cfg.episode_length,
              isinstance(env.observation_size,dict),reset,step)
        z = np.array([sim._cube_z(s) for s in traj])
        metrics = {k:np.asarray([float(s.metrics[k]) for s in traj[1:]])
                   for k in ('no_floor_collision','box_target','gripper_box','robot_target_qpos')}
        pos = np.asarray([sim._box_pos(s) for s in traj])
        near = np.asarray([float(s.info['reached_box']) for s in traj[1:]])
        hit = np.flatnonzero(near)
        cases.append(dict(trial=name,checkpoint=index,seed=key,steps=len(traj)-1,
            reached=int(bool(hit.size)), first_reach=int(hit[0]+1) if hit.size else None,
            max_z_cm=round(100*float(z.max()),4),initial_z_cm=round(100*float(z[0]),4),
            drift_cm=round(100*float(np.linalg.norm(pos[-1]-pos[0])),4),
            grasp=int(grasp),success=int(ok),error_m=round(float(d),7),
            floor_steps=int((metrics['no_floor_collision']<0.5).sum()),
            **{k:round(float(v.mean()),7) for k,v in metrics.items()}))
    traces.extend(cases)
    print(name,index,'reach, grasp, ok, floor steps:',*[sum(r[k] for r in cases)
            for k in ('reached','grasp','success','floor_steps')],flush=True)
    Path('traces.json').write_text(json.dumps(traces,indent=2,allow_nan=False))

for name in sys.argv[1:]:
    check_model(name, 499 if name=='max_iters_500' else 1000)
for i in [50,250,500,750]:
    check_model('baseline_dt25',i)
