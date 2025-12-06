#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_phy_measure(path: Path):
    path = Path(path)
    data = json.loads(path.read_text())
    stem = path.stem.replace("_measures", "")
    beta_tag = stem.split("_beta")[-1] if "_beta" in stem else "base"
    label = f"β={beta_tag.replace('p', '.')}" if beta_tag != "base" else "β=base"
    acc = data["codebook_model"]["acc"]["codebook"]
    bits = data["comm"]["codebook_bits"]
    latency = data.get("latency", {}).get("codebook", {}).get("per_sample_ms", None)
    return {"label": label, "accuracy": acc, "bits": bits, "latency": latency}


def load_yolo_metric(path: Path):
    data = json.loads(Path(path).read_text())
    label = Path(path).stem.replace("_metrics_classification", "")
    acc = data["accuracy"] * 100.0
    bits = data["payload_bits_per_sample"]
    latency = data["latency_ms_per_sample"]
    return {"label": f"YOLO-{label}", "accuracy": acc, "bits": bits, "latency": latency}


def main():
    parser = argparse.ArgumentParser(description="Plot accuracy vs compression for PhyDistInf and YOLO baselines.")
    parser.add_argument("--phydistinf", nargs="+", required=True, help="Paths to measures.json files.")
    parser.add_argument("--yolo", nargs="+", required=True, help="Paths to metrics_classification.json files.")
    parser.add_argument("--outdir", default="plots", help="Directory to store generated plots.")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    phy_points = [load_phy_measure(Path(p)) for p in args.phydistinf]
    yolo_points = [load_yolo_metric(Path(p)) for p in args.yolo]

    plt.figure(figsize=(8, 6))
    def plot_points(ax, points, color, marker, jitter=0.02):
        for idx, pt in enumerate(points):
            ax.scatter(pt["bits"], pt["accuracy"], marker=marker, color=color)
            x_offset = pt["bits"] * (1 + jitter * ((idx % 2) * 2 - 1))
            ax.text(x_offset, pt["accuracy"] + 0.5, pt["label"], fontsize=7, color=color)

    fig, ax = plt.subplots(figsize=(8, 6))
    plot_points(ax, phy_points, "tab:blue", "o")
    plot_points(ax, yolo_points, "tab:orange", "s")
    ax.set_xscale("log")
    ax.set_xlabel("Payload (bits per sample, log scale)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs Payload (log scale)")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.savefig(outdir / "accuracy_vs_payload.png", dpi=200, bbox_inches="tight")

    # Inset plot focused on PhyDistInf payload range
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    plot_points(ax2, phy_points, "tab:blue", "o", jitter=0.01)
    ax2.set_xlabel("Payload (bits per sample)")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("PhyDistInf Accuracy vs Payload (zoomed)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    fig2.savefig(outdir / "accuracy_vs_payload_zoom.png", dpi=200, bbox_inches="tight")

    # Latency bars: PhyDistInf (per beta) + YOLO baseline
    fig3, (ax_phy, ax_yolo) = plt.subplots(
        2, 1, figsize=(7, 6), sharex=False, gridspec_kw={"height_ratios": [2, 1]}
    )
    phy_labels = [pt["label"] for pt in phy_points]
    phy_latency = [pt["latency"] or 0.0 for pt in phy_points]
    ax_phy.bar(phy_labels, phy_latency, color="tab:blue")
    ax_phy.set_ylabel("Latency (ms/sample)")
    ax_phy.set_title("PhyDistInf latency (per β)")
    ax_phy.set_ylim(bottom=0)
    ax_phy.grid(True, linestyle="--", alpha=0.3)
    ax_phy.tick_params(axis='x', rotation=30)

    if yolo_points:
        labels = [pt["label"] for pt in yolo_points]
        latencies = [pt["latency"] for pt in yolo_points]
        ax_yolo.bar(labels, latencies, color="tab:orange")
        ax_yolo.set_ylabel("Latency (ms/sample)")
        ax_yolo.set_title("YOLO latency (baseline)")
        ax_yolo.grid(True, linestyle="--", alpha=0.3)
    fig3.tight_layout()
    fig3.savefig(outdir / "latency.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
