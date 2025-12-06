#!/usr/bin/env python3
"""
Plug-and-play COCOeval for YOLO datasets (Roboflow/YOLO format).

Modes:
  (A) WEIGHTS mode: Give --weights and --data; the script runs Ultralytics val(save_json=True),
      finds predictions.json, then runs COCOeval.
  (B) PREDICTIONS mode: Give --pred directly (skip val) and run COCOeval.

Outputs:
  - A compact JSON with the 12 standard COCO stats
  - A CSV row with the 12 stats (+ core YOLO metrics convenience columns)
  - Optional per-class AP CSV (AP@[.5:.95])

Examples:
  # A) Evaluate a weights file on test split
  python scripts/cocoeval_plug.py \
    --data datasets/dataset_optical/data.yaml \
    --split test \
    --weights runs_hpo_final/dataset_optical_data__yolov8n__FINAL_s1_42_*/weights/best.pt \
    --imgsz 640 --device 0 \
    --out-dir reports

  # B) Evaluate an existing predictions.json
  python scripts/cocoeval_plug.py \
    --data datasets/dataset_optical/data.yaml \
    --split test \
    --pred runs_hpo_final/.../predictions.json \
    --out-dir reports

Requirements:
  pip install ultralytics pycocotools pyyaml pandas pillow tqdm
"""

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import pandas as pd
import yaml
from tqdm import tqdm

# Optional Ultralytics import only if running validation
try:
    from ultralytics import YOLO  # noqa: F401
    _UL_OK = True
except Exception:
    _UL_OK = False

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# --------------------------
# YAML / paths helpers
# --------------------------
def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _to_path(v) -> Path:
    return Path(v).expanduser().resolve()


def split_paths_from_yaml(d: dict, split: str) -> Tuple[Path, Path]:
    """
    Resolve image and label directories for a split ('train'|'val'|'test').
    Supports common YOLO/Roboflow layouts:
        images/<split>/, labels/<split>/
        <split>/images, <split>/labels
        <split>/ (images in place) + labels/<split>
    """
    # Prefer explicit keys if present
    key = {"train": "train", "val": "val", "test": "test"}[split]
    img_root = _to_path(d[key]) if key in d else None

    if img_root is None:
        base = _to_path(d.get("path", "."))
        candidates = [base / "images" / split, base / split / "images", base / split]
        for c in candidates:
            if c.exists():
                img_root = c
                break
    if img_root is None:
        raise FileNotFoundError(f"Could not locate images dir for split='{split}' from YAML. "
                                f"Tried explicit key and common patterns.")

    # Deduce labels root
    candidates = [
        img_root.parent / "labels" / img_root.name,  # images/val -> labels/val
        img_root.parent.parent / "labels" / split,   # <ds>/images/val -> <ds>/labels/val
        img_root.parent / "labels",                  # <split>/images -> <split>/labels
        img_root.with_name("labels"),                # <split> -> sibling 'labels'
    ]
    lbl_root = None
    for c in candidates:
        if c.exists():
            lbl_root = c.resolve()
            break
    if lbl_root is None:
        raise FileNotFoundError(f"Could not locate labels dir for split='{split}'. Checked: {candidates}")

    return img_root.resolve(), lbl_root


def gather_images(img_root: Path) -> List[Path]:
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    imgs = sorted([p for p in img_root.rglob("*") if p.suffix.lower() in exts])
    if not imgs:
        raise FileNotFoundError(f"No images found under {img_root}")
    return imgs


def label_for_image(img_path: Path, img_root: Path, lbl_root: Path) -> Path:
    """
    Map image path to label path. We try to preserve relative structure under split root.
    """
    try:
        rel = img_path.relative_to(img_root).with_suffix(".txt")
        return lbl_root / rel
    except Exception:
        # Fallback: flat mapping by basename
        return lbl_root / f"{img_path.stem}.txt"


# --------------------------
# Build COCO GT from YOLO
# --------------------------
def build_coco_gt(data_yaml: str, split: str, out_json: Path) -> Dict:
    d = load_yaml(data_yaml)
    names = d.get("names", None)
    if isinstance(names, dict):
        # names can be a dict {0:"class0", 1:"class1", ...}
        names = [names[i] for i in range(len(names))]
    if not isinstance(names, list):
        raise ValueError("data.yaml must include 'names' (list) for category mapping.")

    img_root, lbl_root = split_paths_from_yaml(d, split)
    images = gather_images(img_root)

    categories = [{"id": i + 1, "name": n, "supercategory": "object"} for i, n in enumerate(names)]
    images_coco = []
    annotations = []
    ann_id = 1

    # Read image sizes (better COCOeval). Pillow is a soft dependency.
    try:
        from PIL import Image
        use_pil = True
    except Exception:
        Image = None
        use_pil = False

    for i, img_path in enumerate(tqdm(images, desc=f"COCO-GT [{split}]")):
        if use_pil:
            try:
                with Image.open(img_path) as im:
                    w, h = im.size
            except Exception:
                w, h = -1, -1
        else:
            w, h = -1, -1

        image_id = i + 1
        images_coco.append({
            "id": image_id,
            "file_name": str(img_path.relative_to(img_root)),
            "width": w,
            "height": h
        })

        lbl_path = label_for_image(img_path, img_root, lbl_root)
        if not lbl_path.exists():
            continue
        with open(lbl_path, "r") as lf:
            for line in lf:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:5])  # normalized
                if w > 0 and h > 0:
                    x = (cx - bw / 2.0) * w
                    y = (cy - bh / 2.0) * h
                    ww = bw * w
                    hh = bh * h
                else:
                    # Fallback scaling if size unknown (not ideal; install Pillow)
                    scale = 1_000_000.0
                    x = (cx - bw / 2.0) * scale
                    y = (cy - bh / 2.0) * scale
                    ww = bw * scale
                    hh = bh * scale

                annotations.append({
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": cls + 1,      # 1-based ids
                    "bbox": [x, y, ww, hh],
                    "area": ww * hh,
                    "iscrowd": 0,
                    "segmentation": [],
                })
                ann_id += 1

    coco = {
        "info": {
            "description": f"Auto-built COCO GT for split='{split}'",
            "version": "1.0",
            "year": 2025
        },
        "licenses": [],
        "images": images_coco,
        "annotations": annotations,
        "categories": categories}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(coco))
    return coco



# --------------------------
# COCO evaluation
# --------------------------
def run_coco_eval(gt_json_path: Path, pred_json_path: Path) -> Dict:
    coco_gt = COCO(str(gt_json_path))
    coco_dt = coco_gt.loadRes(str(pred_json_path))
    coco_eval = COCOeval(coco_gt, coco_dt, iouType='bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats = coco_eval.stats.tolist()
    keys = [
        "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
        "AR_1", "AR_10", "AR_100", "AR_small", "AR_medium", "AR_large"
    ]
    metrics = dict(zip(keys, stats))
    return metrics


def per_class_ap(gt_json_path: Path, pred_json_path: Path) -> Dict[str, float]:
    """
    Compute AP@[.5:.95] per category (average over IoUs, area=all, maxDets=100).
    Returns {class_name: ap}.
    """
    coco_gt = COCO(str(gt_json_path))
    coco_dt = coco_gt.loadRes(str(pred_json_path))
    coco_eval = COCOeval(coco_gt, coco_dt, iouType='bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()

    precisions = coco_eval.eval['precision']  # shape: [T, R, K, A, M]
    # IoU average across all thresholds (T), recall averaged implicitly when -1 filtered
    # area idx for "all" is 0, maxDets idx for 100 is 2 in standard COCOeval
    T, R, K, A, M = precisions.shape
    iou_slice = range(T)
    area_idx = 0
    maxdet_idx = 2

    cat_ids = coco_gt.getCatIds()
    cats = coco_gt.loadCats(cat_ids)
    id_to_name = {c["id"]: c["name"] for c in cats}

    out = {}
    for k_idx, cat_id in enumerate(cat_ids):
        p = precisions[iou_slice, :, k_idx, area_idx, maxdet_idx]
        p = p[p > -1]  # filter invalid entries
        ap = float(p.mean()) if p.size else float('nan')
        out[id_to_name[cat_id]] = ap
    return out


# --------------------------
# Validation (predictions)
# --------------------------
def run_val_and_get_predictions(weights: Path, data_yaml: str, split: str, imgsz: int, device: str,
                                project: Optional[Path], name_hint: str) -> Path:
    if not _UL_OK:
        raise RuntimeError("Ultralytics not available. Install with: pip install ultralytics")

    model = YOLO(str(weights))
    kwargs = {
        "data": data_yaml,
        "imgsz": imgsz,
        "device": device,
        "split": split,
        "plots": False,
        "save_json": True,  # required for COCOeval & predictions.json
    }
    if project:
        kwargs["project"] = str(project)
        kwargs["name"] = name_hint

    res = model.val(**kwargs)  
    # Ultralytics writes predictions.json under the run directory
    # Find it: prefer the project/name dir if provided
    if project:
        run_dir = next(sorted((project / name_hint).glob("*")) , project / name_hint)  # tolerate UL subfolders
        pred = project / name_hint / "predictions.json"
        if pred.exists():
            return pred
    # fallback: search under ultralytics default runs/val*
    matches = list(Path("runs").rglob("predictions.json"))
    if not matches:
        raise FileNotFoundError("predictions.json not found after val().")
    return matches[-1]


# --------------------------
# Main
# --------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to data.yaml")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"], help="Which split to evaluate")
    ap.add_argument("--weights", default=None, help="Path or glob to a YOLO .pt (if set, will run val to create predictions.json)")
    # Accept both --pred and --predictions
    ap.add_argument("--pred", default=None, help="Path to an existing predictions.json (skips val)")
    ap.add_argument("--predictions", default=None, help="Alias for --pred")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out-dir", default="reports", help="Directory to write JSON/CSV outputs")
    ap.add_argument("--per-class-ap", action="store_true", help="Also write per-class AP@[.5:.95] CSV")
    args = ap.parse_args()

    # Normalize alias
    if args.pred is None and args.predictions is not None:
        args.pred = args.predictions

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect prediction files to evaluate
    pred_files: List[Tuple[Path, str]] = []

    if args.pred:
        # Direct predictions.json path (single)
        pred = Path(args.pred).resolve()
        if not pred.exists():
            raise FileNotFoundError(f"--pred not found: {pred}")
        pred_files.append((pred, pred.parent.name))

    elif args.weights:
        # Accept glob of weights (evaluate each)
        weights_list = []
        for w in glob.glob(args.weights):
            p = Path(w).resolve()
            if p.is_file():
                weights_list.append(p)
        if not weights_list:
            raise FileNotFoundError(f"No weights found for pattern: {args.weights}")

        for w in weights_list:
            # name hint: <weights_parent>__<weights_stem>__<split>
            name_hint = f"{w.parent.name}__{w.stem}__{args.split}"
            try:
                pred = run_val_and_get_predictions(
                    weights=w,
                    data_yaml=args.data,
                    split=args.split,
                    imgsz=args.imgsz,
                    device=args.device,
                    project=out_dir / "val_runs",
                    name_hint=name_hint
                )
                pred_files.append((pred, name_hint))
            except Exception as e:
                print(f"[WARN] Validation failed for {w}: {e}")

    else:
        raise ValueError("Please provide either --weights (to run val) or --pred (existing predictions.json).")

    # Build / reuse COCO GT once (per split)
    data_yaml_path = Path(args.data).resolve()
    gt_json = out_dir / f"coco_gt_{Path(args.data).stem}_{args.split}.json"
    if not gt_json.exists():
        build_coco_gt(str(data_yaml_path), args.split, gt_json)

    # Evaluate each predictions.json with COCOeval
    rows = []
    for pred_path, tag in pred_files:
        print(f"\n== COCOeval: {tag} ==")
        metrics = run_coco_eval(gt_json, pred_path)

        # Save metrics JSON
        json_out = out_dir / f"coco_eval__{tag}.json"
        json_out.write_text(json.dumps({
            "data_yaml": str(data_yaml_path),
            "split": args.split,
            "predictions_json": str(pred_path),
            "ground_truth_json": str(gt_json),
            "metrics": metrics
        }, indent=2))
        print(f"Saved metrics JSON -> {json_out}")

        # Optional per-class AP
        per_class_csv_path = None
        if args.per_class_ap:
            apc = per_class_ap(gt_json, pred_path)
            per_class_csv_path = out_dir / f"per_class_ap__{tag}.csv"
            pd.DataFrame(
                [{"class": k, "AP": v} for k, v in apc.items()]
            ).sort_values("class").to_csv(per_class_csv_path, index=False)
            print(f"Saved per-class AP CSV -> {per_class_csv_path}")

        # Add a CSV row (12 COCO stats + convenience columns)
        row = {
            "tag": tag,
            "data_yaml": str(data_yaml_path),
            "split": args.split,
            "predictions_json": str(pred_path),
            "ground_truth_json": str(gt_json),
            # 12 standard COCO stats:
            "AP": metrics["AP"],
            "AP50": metrics["AP50"],
            "AP75": metrics["AP75"],
            "AP_small": metrics["AP_small"],
            "AP_medium": metrics["AP_medium"],
            "AP_large": metrics["AP_large"],
            "AR_1": metrics["AR_1"],
            "AR_10": metrics["AR_10"],
            "AR_100": metrics["AR_100"],
            "AR_small": metrics["AR_small"],
            "AR_medium": metrics["AR_medium"],
            "AR_large": metrics["AR_large"],
            # Convenience aliases to match your other reports:
            "map5095": metrics["AP"],
            "map50": metrics["AP50"],
            "map75": metrics["AP75"],
            "per_class_csv": str(per_class_csv_path) if per_class_csv_path else "",
        }
        rows.append(row)

    # Write a combined CSV for all evaluated files
    if rows:
# Write combined CSV
        df = pd.DataFrame(rows)
        csv_out = out_dir / f"coco_eval_summary_{args.split}.csv"
        df.to_csv(csv_out, index=False)
        print(f"\nSaved summary CSV -> {csv_out}")
        print(df.tail(min(len(df), 10)).to_string(index=False))

        # Also write a compact 'summary.csv' for backwards-compat:
        # Use the last evaluated row (or choose one by tag if you prefer)
        last = df.iloc[-1]
        compact = pd.DataFrame([{
            "map5095": last["map5095"],
            "map50": last["map50"],
            "map75": last["map75"]
        }])
        compact.to_csv(out_dir / "summary.csv", index=False)

    else:
        print("No successful evaluations to summarize.")


if __name__ == "__main__":
    main()
