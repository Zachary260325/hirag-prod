#!/usr/bin/env python3
"""
Generate a summary table (CSV + Markdown) from translation evaluation JSON files.

Scans a logs directory for files named like `translation_eval_*.json`, extracts
common fields, and writes `results_table_{timestamp}.csv` and
`results_table_{timestamp}.md` into the same logs directory.

Usage:
  python tools/generate_translation_table.py --logs /chatbot/logs

The script uses only standard library modules so it should run in the project's
venv without extra dependencies.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from glob import glob
from pathlib import Path
from typing import Any, Dict, List


def discover_files(logs_dir: Path, pattern: str) -> List[Path]:
    return [Path(p) for p in glob(str(logs_dir / pattern))]


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_row(data: Dict[str, Any], filename: str) -> Dict[str, Any]:
    # Defensive extraction with sensible defaults to tolerate variations
    model_name = data.get("model_name") or data.get("model", "unknown")
    direction = data.get("direction") or data.get("task") or "unknown"
    dataset_info = data.get("dataset_info", {}) or {}
    num_samples = dataset_info.get("num_samples")
    evaluated_samples = dataset_info.get("evaluated_samples")
    blocked_samples = dataset_info.get("blocked_samples")

    metrics = data.get("metrics", {}) or {}
    # In some save files metrics may be top-level or nested differently;
    # attempt common fallbacks
    bleu = metrics.get("bleu")
    chrf = metrics.get("chrf")

    return {
        "file": filename,
        "model_name": model_name,
        "direction": direction,
        "num_samples": num_samples,
        "evaluated_samples": evaluated_samples,
        "blocked_samples": blocked_samples,
        "bleu": bleu,
        "chrf": chrf,
    }


def write_csv(rows: List[Dict[str, Any]], out_path: Path) -> None:
    if not rows:
        print("No rows to write to CSV.")
        return

    fieldnames = [
        "file",
        "model_name",
        "direction",
        "num_samples",
        "evaluated_samples",
        "blocked_samples",
        "bleu",
        "chrf",
    ]

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def write_markdown(rows: List[Dict[str, Any]], out_path: Path) -> None:
    if not rows:
        print("No rows to write to Markdown.")
        return

    headers = [
        "File",
        "Model",
        "Direction",
        "# samples",
        "# evaluated",
        "# blocked",
        "BLEU",
        "chrF",
    ]

    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "---|" * len(headers))

    for r in rows:
        line = "| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r.get("file", ""),
            r.get("model_name", ""),
            r.get("direction", ""),
            r.get("num_samples", ""),
            r.get("evaluated_samples", ""),
            r.get("blocked_samples", ""),
            _fmt_float(r.get("bleu")),
            _fmt_float(r.get("chrf")),
        )
        lines.append(line)

    out_path.write_text("\n".join(lines), encoding="utf-8")


def _fmt_float(v: Any) -> str:
    if v is None:
        return ""
    try:
        return f"{float(v):.2f}"
    except Exception:
        return str(v)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate CSV/Markdown summary from translation eval JSON files"
    )
    parser.add_argument(
        "--logs",
        type=Path,
        default=Path("logs"),
        help="Logs directory to scan (default: logs)",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="translation_eval_*.json",
        help="Glob pattern to find result JSON files",
    )
    args = parser.parse_args()

    logs_dir = args.logs
    if not logs_dir.exists():
        print(f"Logs directory does not exist: {logs_dir}")
        return 2

    files = discover_files(logs_dir, args.pattern)
    if not files:
        print(f"No files found matching {args.pattern} in {logs_dir}")
        return 0

    rows = []
    for p in sorted(files):
        try:
            data = load_json(p)
            row = extract_row(data, p.name)
            rows.append(row)
        except Exception as e:
            print(f"Failed to parse {p}: {e}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = logs_dir / f"results_table_{timestamp}.csv"
    md_path = logs_dir / f"results_table_{timestamp}.md"

    write_csv(rows, csv_path)
    write_markdown(rows, md_path)

    print(f"Wrote CSV: {csv_path}")
    print(f"Wrote Markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
