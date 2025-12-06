#!/usr/bin/env python3
"""
Compute classification-style baseline metrics for the YOLOv10 runs.

The output mirrors the PhyDistInf reporting (accuracy, payload, latency) so we
can compare the detector baseline against the ResNet/codebook pipeline.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

from ultralytics import YOLO

WORKSPACE = Path(__file__).resolve().parents[1]
DATASETS = {
    "optical": WORKSPACE / "datasets" / "dataset_optical",
    "thermal": WORKSPACE / "datasets" / "dataset_thermal",
    "combined": WORKSPACE / "datasets" / "dataset_combined",
}


def load_image_paths(dataset_dir: Path, split: str) -> List[Path]:
    images_dir = dataset_dir / split / "images"
    if not images_dir.exists():
        raise FileNotFoundError(f"Missing images directory: {images_dir}")
    return sorted(p for p in images_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})


def load_ground_truth(dataset_dir: Path, split: str) -> Dict[str, int]:
    """
    Map image stem -> binary label (0=defect, 1=no-defect) using YOLO label files.
    """
    labels_dir = dataset_dir / split / "labels"
    gt = {}
    for img_path in load_image_paths(dataset_dir, split):
        label = 1  # default: no defect
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            with open(label_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    cls = int(float(line.split()[0]))
                    if cls == 0:
                        label = 0
                        break
        gt[img_path.as_posix()] = label
    return gt


def predict_labels(
    model: YOLO,
    image_paths: List[Path],
    device: str,
    imgsz: int,
    conf: float,
) -> Tuple[List[int], List[float]]:
    preds = []
    latencies: List[float] = []
    for img_path in image_paths:
        t0 = time.perf_counter()
        results = model.predict(
            source=str(img_path),
            imgsz=imgsz,
            conf=conf,
            device=device,
            verbose=False,
        )
        t1 = time.perf_counter()
        latencies.append(t1 - t0)

        pred_label = 1
        boxes = results[0].boxes
        if boxes is not None and boxes.cls is not None:
            for cls, score in zip(boxes.cls.tolist(), boxes.conf.tolist()):
                if int(cls) == 0 and score >= conf:
                    pred_label = 0
                    break
        preds.append(pred_label)
    return preds, latencies


def compute_payload_bits(image_paths: List[Path]) -> float:
    if not image_paths:
        return 0.0
    total_bytes = sum(p.stat().st_size for p in image_paths)
    return (total_bytes / len(image_paths)) * 8.0


def evaluate(dataset: str, weights: Path, split: str, device: str, imgsz: int, conf: float) -> Dict[str, float]:
    dataset_dir = DATASETS[dataset]
    image_paths = load_image_paths(dataset_dir, split)
    gt_map = load_ground_truth(dataset_dir, split)
    model = YOLO(str(weights))
    preds, latencies = predict_labels(model, image_paths, device, imgsz, conf)

    correct = 0
    for img_path, pred in zip(image_paths, preds):
        correct += int(pred == gt_map[img_path.as_posix()])
    accuracy = correct / len(image_paths) if image_paths else 0.0
    avg_latency_ms = (sum(latencies) / len(latencies) * 1000.0) if latencies else 0.0
    payload_bits = compute_payload_bits(image_paths)

    return {
        "dataset": dataset,
        "weights": weights.as_posix(),
        "split": split,
        "sample_count": len(image_paths),
        "accuracy": accuracy,
        "payload_bits_per_sample": payload_bits,
        "latency_ms_per_sample": avg_latency_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute YOLOv10 baseline metrics (accuracy/payload/latency).")
    parser.add_argument("--dataset", choices=DATASETS.keys(), required=True)
    parser.add_argument("--weights", type=str, required=True, help="Path to YOLO checkpoint (best.pt).")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out", type=str, default=None, help="Optional path to write JSON metrics.")
    args = parser.parse_args()

    weights_path = Path(args.weights).expanduser().resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    metrics = evaluate(args.dataset, weights_path, args.split, args.device, args.imgsz, args.conf)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(metrics, f, indent=2)
    else:
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
