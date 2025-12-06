#!/usr/bin/env python3
"""
Plot accuracy vs PSNR for multiple modulation configs (AWGN).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt


def load_measures(paths: List[str]) -> List[Tuple[float, float]]:
    rows = []
    for path in paths:
        path = Path(path)
        data = json.loads(path.read_text())
        stem = path.stem.replace("_measures", "")
        psnr_token = [token for token in stem.split("_") if token.startswith("psnr")][-1]
        psnr_db = float(psnr_token.replace("psnr", "").replace("p", ".").replace("dB", ""))
        rows.append((psnr_db, data["codebook_model"]["acc"]["codebook"]))
    rows.sort(key=lambda r: r[0])
    return rows


def main():
    parser = argparse.ArgumentParser(description="Plot AWGN PSNR sweeps for different modulations.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--series",
        nargs="+",
        required=True,
        help="Pairs of label=path1,path2,... (comma separated list of measures).",
    )
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(7, 4))
    for entry in args.series:
        label, files_str = entry.split("=")
        paths = files_str.split(",")
        rows = load_measures(paths)
        ax.plot(
            [psnr for psnr, _ in rows],
            [acc for _, acc in rows],
            marker="o",
            label=label,
        )
    ax.set_xlabel("PSNR (dB)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"{args.dataset.capitalize()} AWGN: Accuracy vs PSNR")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "psnr_modulation_accuracy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
