"""Package the verified NRO and the matching Git source snapshot."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from verify_nro import inspect_nro

ROOT = Path(__file__).resolve().parents[1]
NRO = "SwitchTrainNX.nro"
SD_PACKAGE = "SwitchTrainNX-SD-Package.zip"
SOURCE_PACKAGE = "SwitchTrainNX-Source.zip"
SUBFOLDERS = (
    "models",
    "datasets",
    "checkpoints",
    "exports",
    "adapters",
    "benchmarks",
    "logs",
    "config",
    "examples",
)
PACKAGE_DOCS = (
    "README.md",
    "USER_GUIDE_DE.md",
    "TEST_REPORT.md",
    "HARDWARE_SUPPORT.md",
    "TRAINING_SUPPORT.md",
    "ARCHITECTURE.md",
    "BUILD.md",
    "assets/brand/readme-banner.png",
)


def git(*args):
    return subprocess.check_output(("git", *args), cwd=ROOT, text=True).strip()


def write_zip_entry(archive, path, data=b""):
    info = ZipInfo(path)
    info.create_system = 3
    info.external_attr = (
        (0o40755 << 16 | 0x10) if path.endswith("/") else 0o100644 << 16
    )
    archive.writestr(info, data, compress_type=ZIP_DEFLATED)


def main():
    if git("status", "--porcelain"):
        raise SystemExit(
            "Commit the release sources before packaging the Git snapshot."
        )
    revision = git("rev-parse", "HEAD")
    nro = (ROOT / "switch" / NRO).read_bytes()
    metadata = inspect_nro(nro)
    notices = sorted((ROOT / "licenses").iterdir())
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="release-", dir=dist) as temp:
        out = Path(temp)
        (out / NRO).write_bytes(nro)
        prefix = "switch/SwitchTrainNX/"
        with ZipFile(out / SD_PACKAGE, "w") as archive:
            write_zip_entry(archive, prefix + NRO, nro)
            for name in SUBFOLDERS:
                write_zip_entry(archive, f"{prefix}{name}/")
            for notice in notices:
                write_zip_entry(
                    archive, f"{prefix}licenses/{notice.name}", notice.read_bytes()
                )
        subprocess.run(
            (
                "git",
                "archive",
                "--format=zip",
                "--prefix=SwitchTrainNX/",
                "-o",
                str(out / SOURCE_PACKAGE),
                revision,
            ),
            cwd=ROOT,
            check=True,
        )
        for doc in (*PACKAGE_DOCS, *(notice.relative_to(ROOT) for notice in notices)):
            target = out / doc
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / doc, target)
        (out / "BUILD_REPORT.md").write_text(
            "# Build report\n\n"
            f"Source commit `{revision}`.\n\n"
            "The release script passed the host tests, verified the AArch64 ELF, and inspected "
            "the NRO, icon, NACP and embedded DKSH module. Physical Switch testing is pending.\n\n"
            f"```json\n{json.dumps(metadata, indent=2)}\n```\n",
            encoding="utf-8",
        )
        files = sorted(path for path in out.rglob("*") if path.is_file())
        (out / "SHA256SUMS.txt").write_text(
            "".join(
                f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(out).as_posix()}\n"
                for path in files
            ),
            encoding="ascii",
        )
        for path in (*files, out / "SHA256SUMS.txt"):
            target = dist / path.relative_to(out)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, target)
    print(f"Packaged {dist}")


if __name__ == "__main__":
    main()
