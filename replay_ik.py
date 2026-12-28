"""Render saved trajectories in the course model. Requires ffmpeg."""
from pathlib import Path
import subprocess
import numpy as np
import mujoco as mj
import inference as sim

cfg = sim.registry.get_default_config(sim.ENV_NAME)
cfg.sim_dt = .0025
env = sim.registry.load(sim.ENV_NAME, config=cfg)
m = env.mj_model
m.vis.quality.shadowsize = 512
m.vis.global_.offwidth, m.vis.global_.offheight = 960, 720
cam = mj.MjvCamera()
cam.lookat[:] = [.46, 0, .28]
cam.distance, cam.elevation, cam.azimuth = 1.53, -27, 119
d = mj.MjData(m)
with mj.Renderer(m, height=720, width=960) as ren:
    for path in sorted(Path('.').glob('ik_motion_*.npz')):
        data = np.load(path)
        d.mocap_pos[0] = data['target']
        cmd = ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt',
               'rgb24', '-s', '960x720', '-framerate', '25', '-i', '-', '-vcodec',
               'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', str(path.with_suffix('.mp4'))]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
            for q in data['qpos'][::2]:
                d.qpos[:] = q
                mj.mj_forward(m, d)
                ren.update_scene(d, camera=cam)
                p.stdin.write(ren.render().tobytes())
            p.stdin.close()
            if p.wait():
                raise RuntimeError('ffmpeg failed')
        print(path, 'rendered', flush=True)
