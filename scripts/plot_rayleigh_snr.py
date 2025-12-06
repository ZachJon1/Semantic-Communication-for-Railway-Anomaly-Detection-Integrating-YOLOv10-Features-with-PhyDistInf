#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def parse_snr_from_name(path: Path) -> float:
    stem = path.stem.replace("_measures", "")
    snr_tokens = [token for token in stem.split("_") if token.startswith("snr")]
    if not snr_tokens:
        raise ValueError(f"Cannot infer SNR from {path}")
    token = snr_tokens[-1]
    value = token.replace("snr", "").replace("p", ".").replace("dB", "")
    return float(value)


def load_measure(path: Path) -> dict:
    data = json.loads(path.read_text())
    snr_db = parse_snr_from_name(path)
    return {
        "snr_db": snr_db,
        "codebook_acc": data["codebook_model"]["acc"]["codebook"],
        "original_acc": data["codebook_model"]["acc"]["ori"],
        "unmodified_acc": data["unmodified_model"]["acc"],
        "payload_bits": data["comm"]["codebook_bits"],
        "baseline_bits": data["comm"]["baseline_bits"],
        "codebook_latency": data.get("latency", {}).get("codebook", {}).get("per_sample_ms", 0.0),
        "unmodified_latency": data.get("latency", {}).get("unmodified", {}).get("per_sample_ms", 0.0),
    }


def plot_accuracy(rows, outdir: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    snrs = [row["snr_db"] for row in rows]
    ax.plot(snrs, [row["codebook_acc"] for row in rows], marker="o", label="Codebook")
    ax.plot(snrs, [row["unmodified_acc"] for row in rows], marker="s", label="Unmodified")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs SNR (Rayleigh channel)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.savefig(outdir / "rayleigh_accuracy_vs_snr.png", dpi=200, bbox_inches="tight")


def plot_latency(rows, outdir: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    snrs = [row["snr_db"] for row in rows]
    ax.plot(snrs, [row["codebook_latency"] for row in rows], marker="o", label="Codebook")
    ax.plot(snrs, [row["unmodified_latency"] for row in rows], marker="s", label="Unmodified")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Latency (ms/sample)")
    ax.set_title("Latency vs SNR (Rayleigh channel)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.savefig(outdir / "rayleigh_latency_vs_snr.png", dpi=200, bbox_inches="tight")


def plot_payload(rows, outdir: Path):
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(
        [row["snr_db"] for row in rows],
        [row["payload_bits"] for row in rows],
        marker="o",
        label="Codebook payload",
    )
    ax.plot(
        [row["snr_db"] for row in rows],
        [row["baseline_bits"] for row in rows],
        linestyle="--",
        label="Baseline payload",
    )
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Bits per sample")
    ax.set_title("Payload vs SNR (Rayleigh channel)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.savefig(outdir / "rayleigh_payload_vs_snr.png", dpi=200, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description="Plot Rayleigh SNR sweep metrics.")
    parser.add_argument("--measures", nargs="+", required=True, help="List of measures.json paths.")
    parser.add_argument("--outdir", required=True, help="Directory to store plots.")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = [load_measure(Path(p)) for p in args.measures]
    rows.sort(key=lambda r: r["snr_db"])

    plot_accuracy(rows, outdir)
    plot_latency(rows, outdir)
    plot_payload(rows, outdir)


if __name__ == "__main__":
    main()
