"""Common settings for all comparisons, including the control."""
from dataclasses import dataclass

REVISION = "7b619089325f4f4abf04c5712b473fbce113ffc0"
SOURCE_URL = "https://github.com/novikov-denis/ap-physicalai-1.git"
N_ENVS = 1024
SIM_DT = 0.0025
SEED = 1
EPISODES = range(42, 52)
THRESHOLD_M = 0.05


@dataclass(frozen=True)
class Trial:
    name: str
    iterations: int = 1001
    field: str | None = None
    weight: float | None = None

    def train_source(self, original: str) -> str:
        # Keep the original loader, metrics and RSL-RL numerical checks.
        anchor = "    raw_env = registry.load(ENV_NAME, config=env_cfg)"
        if original.count(anchor) != 1:
            raise ValueError("Check upstream train.py revision")
        lines = [f"    env_cfg.sim_dt = {SIM_DT}", "    torch.manual_seed(args.seed)"]
        if self.field is not None:
            lines.append(f"    env_cfg.reward_config.scales.{self.field} = {self.weight}")
        return original.replace(anchor, "\n".join([*lines, anchor]))

    def arguments(self):
        return [
            "--exp_name", self.name, "--max_iters", str(self.iterations),
            "--num_envs", str(N_ENVS), "--seed", str(SEED), "--save_interval", "50",
        ]


TRIALS = (
    Trial("baseline_dt25"),
    Trial("max_iters_500", 500),
    Trial("box_target_strong", field="box_target", weight=40.0),
    Trial("qpos_strong", field="robot_target_qpos", weight=30.0),
    Trial("floor_2p5", field="no_floor_collision", weight=2.5),
)
BY_NAME = {trial.name: trial for trial in TRIALS}
