import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main(executable):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        dataset = root / "train.txt"
        model = root / "model.stnx"
        uninterrupted = root / "uninterrupted.stnx"
        dataset.write_text("rail yard at dawn. " * 100, encoding="utf-8")

        def run(*args, expected=0):
            process = subprocess.run(
                [executable, *map(str, args)], capture_output=True, check=False
            )
            if process.returncode != expected:
                raise RuntimeError(process.stderr.decode(errors="replace"))
            return process.stdout

        run("train", dataset, model, 2, 23)
        history = root / "history.csv"
        history.write_bytes(run("resume", dataset, model, 3))
        run("train", dataset, uninterrupted, 5, 23)
        assert model.read_bytes() == uninterrupted.read_bytes()
        metadata = json.loads(run("inspect", model))
        assert metadata["step"] == 5
        assert metadata["dataset_id"] and metadata["validation_loss"] > 0
        assert run("sample", model, "rail", 4).startswith(b"rail")
        run("merge", model, root / "invalid.stna", model, expected=1)
        output = root / "report"
        subprocess.run(
            [
                sys.executable,
                Path(__file__).resolve().parents[1] / "tools/experiment_report.py",
                output,
                "--cli",
                executable,
                "--checkpoint",
                model,
                "--dataset",
                dataset,
                "--history",
                history,
            ],
            check=True,
        )
        assert json.loads((output / "run.json").read_text())["model"]["step"] == 5
        for line in (output / "SHA256SUMS.txt").read_text().splitlines():
            digest, name = line.split("  ", 1)
            assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
        original = model.read_bytes()
        run("train", dataset, model, 1, expected=1)
        dataset.write_text("river " * 100, encoding="utf-8")
        run("resume", dataset, model, 1, expected=1)
        assert model.read_bytes() == original


if __name__ == "__main__":
    main(sys.argv[1])
