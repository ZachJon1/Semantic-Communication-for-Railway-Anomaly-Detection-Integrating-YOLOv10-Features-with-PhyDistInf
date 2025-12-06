#!/usr/bin/env python3
"""
Overlay PSK and QAM Rayleigh sweeps for a given dataset.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def parse_measures(paths):
    rows = []
    for path in paths:
        path = Path(path)
        data = json.loads(path.read_text())
        stem = path.stem.replace("_measures", "")
        snr_token = [token for token in stem.split("_") if token.startswith("snr")][-1]
        snr_db = float(snr_token.replace("snr", "").replace("p", ".").replace("dB", ""))
        rows.append(
            {
                "snr_db": snr_db,
                "accuracy": data["codebook_model"]["acc"]["codebook"],
                "latency_ms": data["latency"]["codebook"]["per_sample_ms"],
            }
        )
    rows.sort(key=lambda r: r["snr_db"])
    return rows


def plot_compare(psk_rows, qam_rows, outdir: Path, dataset: str):
    outdir.mkdir(parents=True, exist_ok=True)
    fig, (ax_acc, ax_lat) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    ax_acc.plot(
        [r["snr_db"] for r in psk_rows],
        [r["accuracy"] for r in psk_rows],
        marker="o",
        label="PSK",
    )
    ax_acc.plot(
        [r["snr_db"] for r in qam_rows],
        [r["accuracy"] for r in qam_rows],
        marker="s",
        label="QAM",
    )
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_title(f"{dataset.capitalize()} Rayleigh: Accuracy vs SNR")
    ax_acc.grid(True, linestyle="--", alpha=0.3)
    ax_acc.legend()

    ax_lat.plot(
        [r["snr_db"] for r in psk_rows],
        [r["latency_ms"] for r in psk_rows],
        marker="o",
        label="PSK",
    )
    ax_lat.plot(
        [r["snr_db"] for r in qam_rows],
        [r["latency_ms"] for r in qam_rows],
        marker="s",
        label="QAM",
    )
    ax_lat.set_xlabel("SNR (dB)")
    ax_lat.set_ylabel("Latency (ms/sample)")
    ax_lat.set_title("Latency vs SNR")
    ax_lat.grid(True, linestyle="--", alpha=0.3)
    ax_lat.legend()

    fig.tight_layout()
    fig.savefig(outdir / "rayleigh_modulation_accuracy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot PSK vs QAM Rayleigh sweeps.")
    parser.add_argument("--psk", nargs="+", required=True, help="PSK measures.json files.")
    parser.add_argument("--qam", nargs="+", required=True, help="QAM measures.json files.")
    parser.add_argument("--dataset", required=True, help="Dataset name for title.")
    parser.add_argument("--outdir", required=True, help="Output directory.")
    args = parser.parse_args()

    psk_rows = parse_measures(args.psk)
    qam_rows = parse_measures(args.qam)
    plot_compare(psk_rows, qam_rows, Path(args.outdir), args.dataset)


if __name__ == "__main__":
    main()
