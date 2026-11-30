"""Print the headline numbers of result files without dumping whole artifacts.

Nested JSON flattens to ``dotted.key: value`` lines with floats at 4 decimals; lists longer
than three items (reliability bins, per-permutation runs) collapse to their length. CSV files
print their columns and first rows.

    python -m scripts.show_results                       # every file in outputs/results
    python -m scripts.show_results outputs/results/A13_Tiered_ArkPlus.json
    python -m scripts.show_results --rows 12 outputs/results/clinical_threshold_sweep.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

RESULTS_DIR = Path("outputs/results")
_INLINE_LIST_MAX = 3


def _scalar(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def summarize(payload: Any, prefix: str = "") -> list[str]:
    """Flatten ``payload`` into ``key: value`` lines, collapsing long lists to their length."""
    if isinstance(payload, dict):
        lines: list[str] = []
        for key, value in payload.items():
            lines += summarize(value, f"{prefix}.{key}" if prefix else str(key))
        return lines
    if isinstance(payload, list):
        if len(payload) <= _INLINE_LIST_MAX and all(
            not isinstance(v, (dict, list)) for v in payload
        ):
            return [f"{prefix}: [{', '.join(_scalar(v) for v in payload)}]"]
        return [f"{prefix}: [{len(payload)} items]"]
    return [f"{prefix}: {_scalar(payload)}"]


def _show_csv(path: Path, rows: int) -> list[str]:
    with path.open(encoding="utf-8") as handle:
        records = list(csv.reader(handle))
    if not records:
        return ["(empty)"]
    header, body = records[0], records[1:]
    lines = [f"{len(body)} rows; columns: {', '.join(header)}"]
    for record in body[:rows]:
        cells = []
        for cell in record:
            try:
                cells.append(_scalar(float(cell)) if "." in cell else cell)
            except ValueError:
                cells.append(cell)
        lines.append(" | ".join(cells))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "paths", nargs="*", type=Path, help="result files (default: outputs/results)"
    )
    parser.add_argument("--rows", type=int, default=5, help="CSV rows to print")
    args = parser.parse_args()

    paths = args.paths or sorted(p for p in RESULTS_DIR.iterdir() if p.suffix in {".json", ".csv"})
    for path in paths:
        print(f"== {path}")
        if path.suffix == ".csv":
            lines = _show_csv(path, args.rows)
        else:
            lines = summarize(json.loads(path.read_text(encoding="utf-8")))
        print("\n".join(lines))


if __name__ == "__main__":
    main()
