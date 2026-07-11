"""Experiment 09 — build and smoke-test the distributable benchmark wheel."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import zipfile


ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def run(command: list[str], *, cwd: pathlib.Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="certinv-release-") as directory:
        temporary = pathlib.Path(directory)
        wheel_directory = temporary / "wheel"
        install_directory = temporary / "installed"
        wheel_directory.mkdir()
        build = run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                ".",
                "--no-deps",
                "--wheel-dir",
                str(wheel_directory),
            ],
            cwd=ROOT,
        )
        wheels = list(wheel_directory.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"expected one wheel, found {len(wheels)}")
        wheel = wheels[0]
        install = run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--target",
                str(install_directory),
                str(wheel),
            ],
            cwd=temporary,
        )
        smoke_code = "\n".join(
            [
                "import json, sys",
                f"sys.path.insert(0, {str(install_directory)!r})",
                "import certinv",
                "from certinv.benchmark import ParameterPoint, standard_tasks",
                "from certinv.ceilings import structured_local_ceiling",
                "tasks = standard_tasks()",
                "assert len(tasks) == 25",
                "point = ParameterPoint(0.5, 0.0, 0.1)",
                "ceiling = structured_local_ceiling(point.to_model(omega=1.0))",
                "assert ceiling.effective_target_information > 0",
                "print(json.dumps({'version': certinv.__version__, 'task_count': len(tasks), 'effective_information': ceiling.effective_target_information}))",
            ]
        )
        smoke = run([sys.executable, "-I", "-c", smoke_code], cwd=temporary)
        smoke_payload = json.loads(smoke.stdout)
        with zipfile.ZipFile(wheel) as archive:
            members = archive.namelist()
        forbidden_roots = ("legacy/", "results/", "tests/", "experiments/")
        forbidden_members = [
            member for member in members if member.startswith(forbidden_roots)
        ]
        digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
        gates = {
            "G-09-1": {
                "pass": smoke_payload["version"] == "0.1.0",
                "criterion": "isolated wheel reports version 0.1.0",
            },
            "G-09-2": {
                "pass": smoke_payload["task_count"] == 25,
                "criterion": "isolated wheel exposes all 25 frozen tasks",
            },
            "G-09-3": {
                "pass": smoke_payload["effective_information"] > 0.0,
                "criterion": "isolated analytic ceiling smoke test is positive",
            },
            "G-09-4": {
                "pass": not forbidden_members,
                "criterion": "wheel excludes experiments, results, tests, and legacy assets",
            },
        }
        passed = all(gate["pass"] for gate in gates.values())
        report = {
            "experiment": "09_release_validation",
            "wheel_filename": wheel.name,
            "wheel_sha256": digest,
            "wheel_member_count": len(members),
            "forbidden_members": forbidden_members,
            "smoke": smoke_payload,
            "gates": gates,
            "pass": passed,
            "build_stdout_tail": build.stdout[-1000:],
            "install_stdout_tail": install.stdout[-1000:],
        }
    (RESULTS / "09_release_validation.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (RESULTS / "09_report.md").write_text(
        "\n".join(
            [
                "# Experiment 09 — release validation",
                "",
                f"Overall: **{'PASS' if passed else 'FAIL'}**",
                "",
                f"Wheel: `{report['wheel_filename']}`",
                "",
                f"SHA-256: `{digest}`",
                "",
                f"Isolated smoke test: `{smoke_payload}`",
                "",
            ]
        )
    )
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
