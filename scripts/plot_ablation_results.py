#!/usr/bin/env python3
"""
Plot modulation and embedding ablation results from consolidated CSVs.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt

BASELINE_ROOT = Path("baseline_results/PhyDistInf")
PLOTS_DIR = Path("plots/ablations")


def load_csv(path: Path) -> List[Dict]:
    rows = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: (float(v) if k not in {"dataset", "modulation", "measures_path"} else v) for k, v in row.items()})
    return rows


def plot_modulation(rows: List[Dict]) -> None:
    datasets = sorted(set(r["dataset"] for r in rows))
    schemes = [("PSK", 12), ("QAM", 12), ("QAM", 20)]
    colors = {
        ("PSK", 12): "tab:blue",
        ("QAM", 12): "tab:orange",
        ("QAM", 20): "tab:green",
    }
    fig, (ax_acc, ax_lat) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    width = 0.22
    legend_handles = []
    for idx, ds in enumerate(datasets):
        ds_rows = {(r["modulation"], int(r["psnr_db"])): r for r in rows if r["dataset"] == ds}
        center = idx
        for jdx, key in enumerate(schemes):
            if key not in ds_rows:
                continue
            x = center + (jdx - (len(schemes) - 1) / 2) * width
            color = colors[key]
            label = f"{key[0]}@{key[1]}dB"
            bar1 = ax_acc.bar(x, ds_rows[key]["accuracy"], width=width, color=color, label=label if (idx == 0) else None)
            ax_lat.bar(x, ds_rows[key]["latency_ms"], width=width, color=color)
            if idx == 0:
                legend_handles.append(bar1)
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_title("Modulation Ablation (accuracy)")
    ax_acc.set_xticks(range(len(datasets)))
    ax_acc.set_xticklabels([])
    ax_acc.legend(loc="lower right")

    ax_lat.set_ylabel("Latency (ms/sample)")
    ax_lat.set_xticks(range(len(datasets)))
    ax_lat.set_xticklabels([ds.capitalize() for ds in datasets])
    ax_lat.set_title("Latency")
    ax_lat.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax_acc.grid(True, axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "modulation_ablation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_embeddings(rows: List[Dict]) -> None:
    datasets = sorted(set(r["dataset"] for r in rows))
    dims = sorted(set(int(r["delta_dim"]) for r in rows))

    def plot_metric(metric: str, ylabel: str, filename: str):
        fig, ax = plt.subplots(figsize=(7, 4))
        for ds in datasets:
            ds_rows = sorted((r for r in rows if r["dataset"] == ds), key=lambda x: x["delta_dim"])
            ax.plot(
                [r["delta_dim"] for r in ds_rows],
                [r[metric] for r in ds_rows],
                marker="o",
                label=ds.capitalize(),
            )
        ax.set_xlabel("Embedding dimension (Δ)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs Δ")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend()
        fig.savefig(PLOTS_DIR / filename, dpi=200, bbox_inches="tight")
        plt.close(fig)

    plot_metric("accuracy", "Accuracy (%)", "embedding_accuracy.png")
    plot_metric("latency_ms", "Latency (ms/sample)", "embedding_latency.png")


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    mod_rows = load_csv(BASELINE_ROOT / "ablations_modulation.csv")
    embed_rows = load_csv(BASELINE_ROOT / "ablations_embeddings.csv")
    plot_modulation(mod_rows)
    plot_embeddings(embed_rows)
    print(f"[INFO] Saved plots under {PLOTS_DIR}")


if __name__ == "__main__":
    main()
