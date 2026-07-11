"""Export the frozen first-release certified benchmark task manifest."""

from __future__ import annotations

import json
import pathlib
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certinv import __version__  # noqa: E402
from certinv.benchmark import standard_tasks  # noqa: E402


def main() -> int:
    tasks = standard_tasks()
    manifest = {
        "schema_version": 1,
        "package_version": __version__,
        "benchmark": "certified-invariants-log-spectrum-v1",
        "task_count": len(tasks),
        "tasks": [task.metadata() for task in tasks],
        "metric_ledgers": {
            "local_information": "effective induced Fisher / exact full effective Fisher",
            "bayes_risk": "prior-integrated declared loss",
            "minimax_risk": "independently maximized worst-cell declared loss",
        },
        "prohibited_merges": [
            "prior RMSE divided by local 1/sqrt(I)",
            "Le Cam separation reported as RMSE without theorem constants",
            "prediction risk reported as representation information",
        ],
    }
    output = ROOT / "results" / "task_manifest.json"
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output} ({len(tasks)} tasks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
