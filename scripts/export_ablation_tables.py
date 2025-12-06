#!/usr/bin/env python3
"""
Collect modulation and embedding ablation metrics into consolidated CSVs.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

DATASETS = ["optical", "thermal", "combined"]
BASELINE_ROOT = Path("baseline_results/PhyDistInf")


def load_measure(path: Path) -> Dict:
    data = json.loads(path.read_text())
    return {
        "accuracy": data["codebook_model"]["acc"]["codebook"],
        "payload_bits": data["comm"]["codebook_bits"],
        "latency_ms": data["latency"]["codebook"]["per_sample_ms"],
        "path": str(path),
    }


def collect_modulations() -> List[Dict]:
    rows = []
    for ds in DATASETS:
        entries = [
            ("PSK", 12, BASELINE_ROOT / f"yolo_features_{ds}_measures.json"),
            ("QAM", 12, BASELINE_ROOT / f"yolo_features_{ds}_qam_measures.json"),
            ("QAM", 20, BASELINE_ROOT / f"yolo_features_{ds}_qam_psnr20_measures.json"),
        ]
        for scheme, psnr, path in entries:
            if not path.exists():
                continue
            metrics = load_measure(path)
            rows.append(
                {
                    "dataset": ds,
                    "modulation": scheme,
                    "psnr_db": psnr,
                    "accuracy": metrics["accuracy"],
                    "payload_bits": metrics["payload_bits"],
                    "latency_ms": metrics["latency_ms"],
                    "measures_path": metrics["path"],
                }
            )
    return rows


def collect_embeddings() -> List[Dict]:
    rows = []
    dims = [8, 16, 32, 64]
    for ds in DATASETS:
        for dim in dims:
            path = BASELINE_ROOT / f"yolo_features_{ds}_embed{dim}_measures.json"
            if not path.exists():
                continue
            metrics = load_measure(path)
            rows.append(
                {
                    "dataset": ds,
                    "delta_dim": dim,
                    "accuracy": metrics["accuracy"],
                    "payload_bits": metrics["payload_bits"],
                    "latency_ms": metrics["latency_ms"],
                    "measures_path": metrics["path"],
                }
            )
    return rows


def write_csv(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    mod_rows = collect_modulations()
    embed_rows = collect_embeddings()

    write_csv(
        BASELINE_ROOT / "ablations_modulation.csv",
        mod_rows,
        ["dataset", "modulation", "psnr_db", "accuracy", "payload_bits", "latency_ms", "measures_path"],
    )
    write_csv(
        BASELINE_ROOT / "ablations_embeddings.csv",
        embed_rows,
        ["dataset", "delta_dim", "accuracy", "payload_bits", "latency_ms", "measures_path"],
    )
    print(f"[INFO] Wrote {len(mod_rows)} modulation rows -> {BASELINE_ROOT / 'ablations_modulation.csv'}")
    print(f"[INFO] Wrote {len(embed_rows)} embedding rows -> {BASELINE_ROOT / 'ablations_embeddings.csv'}")


if __name__ == "__main__":
    main()
