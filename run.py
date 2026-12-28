"""Reproduce the experiments with an isolated checkout of the course repository."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from settings import BY_NAME, REVISION, SOURCE_URL

HOME = Path(__file__).resolve().parent


def prepare(folder):
    if not folder.exists():
        subprocess.run(["git", "clone", "--no-checkout", SOURCE_URL, str(folder)], check=True)
        subprocess.run(["git", "checkout", "--detach", REVISION], cwd=folder, check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=folder, text=True).strip()
    if head != REVISION:
        raise RuntimeError(f"Expected {REVISION}, found {head}")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "*.py"], cwd=folder, check=True)


def train(folder, trial):
    script = folder / f"stable_{trial.name}.py"
    if (folder / "logs" / trial.name).exists() or script.exists():
        raise FileExistsError(f"Use a new --work directory to preserve {trial.name}")
    script.write_text(trial.train_source((folder / "train.py").read_text()))
    cmd = [sys.executable, "-u", script.name, *trial.arguments()]
    print(" ".join(cmd), flush=True)
    with (folder / f"{trial.name}.log").open("x") as log:
        with subprocess.Popen(cmd, cwd=folder, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as proc:
            for line in proc.stdout:
                log.write(line)
                if "Learning iteration" in line or "Mean reward:" in line:
                    print(line.rstrip(), flush=True)
                    log.flush()
            if proc.wait():
                raise RuntimeError(f"Training failed. See {log.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=HOME / "ap-physicalai-1")
    parser.add_argument("--trial", choices=list(BY_NAME), action="append")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    folder = args.work.resolve()
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(folder / ".jax-cache"))
    os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "2"
    prepare(folder)
    for name in args.trial or BY_NAME:
        if not args.evaluate_only:
            train(folder, BY_NAME[name])
        subprocess.run([sys.executable, "-u", str(HOME / "evaluate.py"), name],
                       cwd=folder, check=True)


if __name__ == "__main__":
    main()
