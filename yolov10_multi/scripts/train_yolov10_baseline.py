#!/usr/bin/env python3
"""
Lightweight YOLOv10 fine-tuning helper for the railway datasets.

This script wraps Ultralytics' YOLO API so we can launch reproducible GPU runs
for the optical / thermal / combined datasets that live inside this workspace.
The resulting checkpoints and metrics will be used later by PhyDistInf as both
inputs (feature tensors) and external baselines.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

from ultralytics import YOLO

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = WORKSPACE / "weights" / "yolov10x.pt"
FALLBACK_WEIGHTS = WORKSPACE / "yolo11n.pt"
RUNS_DIR = WORKSPACE / "runs_v10" / "baseline"

DATASETS = {
    "optical": WORKSPACE / "datasets" / "dataset_optical" / "data.yaml",
    "thermal": WORKSPACE / "datasets" / "dataset_thermal" / "data.yaml",
    "combined": WORKSPACE / "datasets" / "dataset_combined" / "data.yaml",
}


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def resolve_data_yaml(dataset: str) -> Path:
    key = dataset.lower()
    if key not in DATASETS:
        raise ValueError(f"Unsupported dataset '{dataset}'. Choose from {list(DATASETS)}.")
    yaml_path = DATASETS[key]
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
    return yaml_path


def resolve_weights(path: Optional[str]) -> Path:
    if path:
        w = Path(path).expanduser()
        if not w.exists():
            raise FileNotFoundError(f"Weights file not found: {w}")
        return w
    if DEFAULT_WEIGHTS.exists():
        return DEFAULT_WEIGHTS
    if FALLBACK_WEIGHTS.exists():
        return FALLBACK_WEIGHTS
    raise FileNotFoundError(
        f"Could not find default weights under {DEFAULT_WEIGHTS} or fallback {FALLBACK_WEIGHTS}. "
        "Provide --weights explicitly."
    )


def collect_metrics(res) -> Dict[str, float]:
    """
    Extract precision/recall/mAP metrics from an Ultralytics val() result in a
    version-agnostic manner.
    """
    metrics = {"precision": None, "recall": None, "map50": None, "map75": None, "map5095": None}
    box = getattr(res, "box", None)
    if box is not None:
        metrics["precision"] = getattr(box, "mp", None)
        metrics["recall"] = getattr(box, "mr", None)
        metrics["map5095"] = getattr(box, "map", None)
        metrics["map50"] = getattr(box, "map50", None)
        metrics["map75"] = getattr(box, "map75", None)

    results_dict = getattr(res, "results_dict", {}) or {}
    def fill(key: str, value):
        if metrics[key] is None and value is not None:
            metrics[key] = value

    fill("precision", results_dict.get("metrics/precision(B)"))
    fill("recall", results_dict.get("metrics/recall(B)"))
    fill("map5095", results_dict.get("metrics/mAP50-95(B)"))
    fill("map50", results_dict.get("metrics/mAP50(B)"))
    fill("map75", results_dict.get("metrics/mAP75(B)"))
    return {k: (float(v) if v is not None else None) for k, v in metrics.items()}


def save_summary(
    path: Path,
    *,
    dataset: str,
    run_dir: Path,
    best_weights: Path,
    metrics: Dict[str, Any],
    train_cfg: Dict[str, Any],
) -> None:
    payload = {
        "dataset": dataset,
        "run_dir": run_dir.as_posix(),
        "best_weights": best_weights.as_posix() if best_weights.exists() else "",
        "metrics": metrics,
        "train_config": train_cfg,
        "timestamp": datetime.now().isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv10 baseline trainer for railway datasets.")
    parser.add_argument("--dataset", choices=DATASETS.keys(), required=True,
                        help="Which dataset to fine-tune on (optical/thermal/combined).")
    parser.add_argument("--weights", type=str, default=None,
                        help=f"Path to initial checkpoint (default: {DEFAULT_WEIGHTS.name} or fallback to {FALLBACK_WEIGHTS.name}).")
    parser.add_argument("--project", type=str, default=str(RUNS_DIR),
                        help="Directory for Ultralytics experiment logs.")
    parser.add_argument("--name", type=str, default=None,
                        help="Optional run name. Defaults to <dataset>__baseline__<timestamp>.")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="0",
                        help="GPU device string understood by Ultralytics (e.g., '0', '0,1', 'cpu').")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--eval-split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--save-json", action="store_true",
                        help="If set, YOLO val() will dump predictions.json for COCOeval.")
    parser.add_argument("--imgsz-train", type=int, default=None,
                        help="Override training image size (defaults to --imgsz).")
    args = parser.parse_args()

    data_yaml = resolve_data_yaml(args.dataset)
    weights_path = resolve_weights(args.weights)
    project_dir = Path(args.project).expanduser().resolve()
    run_name = args.name or f"{args.dataset}__baseline__{timestamp()}"
    train_out = project_dir / run_name
    train_out.parent.mkdir(parents=True, exist_ok=True)

    imgsz_train = args.imgsz_train or args.imgsz
    model = YOLO(str(weights_path))
    train_kwargs = dict(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=imgsz_train,
        device=args.device,
        batch=args.batch,
        workers=args.workers,
        seed=args.seed,
        project=str(project_dir),
        name=run_name,
    )
    print(f"[INFO] Starting YOLOv10 training: dataset={data_yaml}, weights={weights_path}")
    model.train(**train_kwargs)

    best_pt = train_out / "weights" / "best.pt"
    eval_model = YOLO(str(best_pt)) if best_pt.exists() else model
    print(f"[INFO] Evaluating best checkpoint on split='{args.eval_split}' (save_json={args.save_json})")
    eval_res = eval_model.val(
        data=str(data_yaml),
        split=args.eval_split,
        imgsz=args.imgsz,
        device=args.device,
        save_json=args.save_json,
        project=str(train_out / "eval"),
        name=f"{args.eval_split}_metrics",
    )
    metrics = collect_metrics(eval_res)

    summary_path = train_out / "summary.json"
    save_summary(
        summary_path,
        dataset=args.dataset,
        run_dir=train_out,
        best_weights=best_pt if best_pt.exists() else train_out,
        metrics=metrics,
        train_cfg=dict(
            data_yaml=data_yaml.as_posix(),
            weights=str(weights_path),
            epochs=args.epochs,
            imgsz_train=imgsz_train,
            imgsz_eval=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=args.device,
            seed=args.seed,
        ),
    )
    print(f"[INFO] Done. Summary written to {summary_path}")


if __name__ == "__main__":
    main()
