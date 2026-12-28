"""Compare the three captured rollouts with the exported final measurements."""
import json
import numpy as np
from verify_ik import HERE, validate


def main():
    directory = HERE / "data"
    main_series, _ = validate(json.loads((directory / "ik_eval.json").read_text()))
    for r in main_series[:3]:
        file = directory / "motion" / f"ik_motion_{r['seed']}.npz"
        with np.load(file, allow_pickle=False) as captured:
            traj = captured["qpos"]
            if traj.shape != (r["steps"]+1, 16) or not np.isfinite(traj).all():
                raise ValueError(f"{file}: unexpected trajectory")
            np.testing.assert_allclose(captured["target"], r["goal"], atol=1e-6)
            np.testing.assert_allclose(traj[0, 9:12], r["box"], atol=1e-6)
            np.testing.assert_allclose(traj[-1, 9:12], r["final"], atol=1e-6)
            np.testing.assert_allclose(traj[:, 11].max(), r["max_z_m"], atol=1e-6)
            print(file.name, len(traj), "states verified")


if __name__ == "__main__":
    main()
