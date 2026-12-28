"""Recompute the CSVs directly from the five logged runs, without a GPU."""
import csv
from io import StringIO
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

from settings import TRIALS
from summarize import summarize

DATA = Path(__file__).resolve().parent / "data"
COMPONENTS = ("no_floor_collision", "gripper_box", "robot_target_qpos", "box_target")


def components(work, destination):
    with (destination / "components.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["trial", "iteration", *COMPONENTS])
        for trial in TRIALS:
            log = (work / f"{trial.name}.log").read_text()
            columns = []
            for key in COMPONENTS:
                values = re.findall(rf"Mean episode {key}:\s*([-0-9.]+)", log)
                if len(values) != trial.iterations:
                    raise ValueError(f"{trial.name}: incomplete series for {key}")
                columns.append(values)
            for i, row in enumerate(zip(*columns, strict=True)):
                writer.writerow([trial.name, i, *row])


def read_table(path):
    return list(csv.DictReader(StringIO(path.read_text())))


def verify():
    with tempfile.TemporaryDirectory() as temp:
        raw = Path(temp)
        result = raw / "export"
        with ZipFile(DATA / "evidence.zip") as archive:
            for t in TRIALS:
                for name in (f"{t.name}.log", f"logs/{t.name}/eval.json"):
                    file = raw / name
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_bytes(archive.read(name))
        summarize(raw, result)
        components(raw, result)
        for name in ("summary.csv", "curves.csv", "episodes.csv", "components.csv"):
            actual = read_table(result / name)
            if actual != read_table(DATA / name):
                raise ValueError(f"{name}: mismatch with the measurements")
            print(f"{name}: {len(actual)} rows verified")


if __name__ == "__main__":
    verify()
