"""results.json: the single source for every number in the README."""

import json
from pathlib import Path
from typing import Any

RESULTS_PATH = Path(__file__).resolve().parents[1] / "results.json"


def record(key: str, value: Any, path: Path = RESULTS_PATH) -> None:
    results = json.loads(path.read_text()) if path.exists() else {}
    results[key] = value
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(results, indent=2) + "\n")
    partial.replace(path)
