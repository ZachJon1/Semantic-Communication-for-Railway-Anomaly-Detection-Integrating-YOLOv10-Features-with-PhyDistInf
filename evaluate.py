#!/usr/bin/env python3
"""
Utility to collate metrics from multiple PhyDistInf `measures.json` files.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List, Dict


def parse_measure(path: Path) -> Dict[str, float]:
    data = json.loads(path.read_text())
    label = path.stem.replace("_measures", "")
    return {
        "label": label,
        "dataset": data["dataset"]["name"],
        "codebook_acc": data["codebook_model"]["acc"]["codebook"],
        "unmodified_acc": data["unmodified_model"]["acc"],
        "payload_bits": data["comm"]["codebook_bits"],
        "baseline_bits": data["comm"]["baseline_bits"],
        "efficiency": data["comm"]["efficiency"],
        "codebook_latency": data["latency"]["codebook"]["per_sample_ms"],
        "unmodified_latency": data["latency"]["unmodified"]["per_sample_ms"],
        "path": str(path),
    }


def print_table(rows: List[Dict[str, float]]) -> None:
    header = (
        f"{'Label':<45} {'Dataset':<18} {'Codebook Acc (%)':>16} "
        f"{'Unmod Acc (%)':>16} {'Payload (bits)':>14} {'Latency (ms/sample)':>22}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        latency = f"{row['codebook_latency']:.4f} / {row['unmodified_latency']:.4f}"
        print(
            f"{row['label']:<45} {row['dataset']:<18} "
            f"{row['codebook_acc']:>16.2f} {row['unmodified_acc']:>16.2f} "
            f"{row['payload_bits']:>14.2f} {latency:>22}"
        )


def write_csv(rows: List[Dict[str, float]], path: Path) -> None:
    fieldnames = [
        "label",
        "dataset",
        "codebook_acc",
        "unmodified_acc",
        "payload_bits",
        "baseline_bits",
        "efficiency",
        "codebook_latency",
        "unmodified_latency",
        "path",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize PhyDistInf measures.")
    parser.add_argument(
        "--measures",
        nargs="+",
        required=True,
        help="List of measures.json files.",
    )
    parser.add_argument(
        "--out-csv",
        default=None,
        help="Optional CSV path to persist the summary.",
    )
    args = parser.parse_args()

    rows = [parse_measure(Path(path).resolve()) for path in args.measures]
    rows.sort(key=lambda r: r["label"])

    print_table(rows)
    if args.out_csv:
        write_csv(rows, Path(args.out_csv))
        print(f"[INFO] Wrote CSV to {args.out_csv}")


if __name__ == "__main__":
    main()
