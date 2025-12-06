#!/usr/bin/env python3
"""
cross_modal_zero_shot_fromcsv_top3.py  (COCOeval-integrated)

Reads a summary CSV and takes the first K optical + first K thermal weights
(no sorting). For each model, it:
  1) Runs Ultralytics model.val() to get predictions.json and speed.
  2) Runs cocoeval_plug.py on those predictions to compute COCO metrics,
     ensuring mAP@0.75 (map75) is available.
  3) Records per-model metrics and aggregates mean±std, including ms/frame.

Usage:
  python cross_modal_zero_shot_fromcsv_top3.py \
    --summary-csv /path/to/summary.csv \
    --optical-filter "dataset_optical_data" \
    --thermal-filter "dataset_thermal_data" \
    --stage-filter "FINAL_SEED" \
    --k 3 \
    --optical-data /path/to/dataset_optical/data.yaml \
    --thermal-data /path/to/dataset_thermal/data.yaml \
    --imgsz 640 --device 0 \
    --out runs/cross_modal_fromcsv_top3 --split test \
    --coco-plug scripts/cocoeval_plug.py

Requirements:
  pip install ultralytics pandas pyyaml
"""

import argparse, csv, json, math, os, sys, subprocess, glob
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List, Optional

import yaml, pandas as pd

try:
    from ultralytics import YOLO
except Exception:
    print("[ERROR] Ultralytics is required: pip install ultralytics", file=sys.stderr)
    raise


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_yaml(p: str):
    with open(p, "r") as f:
        return yaml.safe_load(f)


def find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def pick_weights_from_row(row: pd.Series, run_dir_col: Optional[str], best_col: Optional[str]) -> Optional[str]:
    if best_col and pd.notna(row.get(best_col)) and str(row.get(best_col)).strip():
        return str(row[best_col]).strip()
    if run_dir_col and pd.notna(row.get(run_dir_col)) and str(row.get(run_dir_col)).strip():
        return str(Path(str(row[run_dir_col]).strip()) / "weights" / "best.pt")
    return None


def collect_first_k_weights(df: pd.DataFrame, k: int, dataset_filter: Optional[str], stage_filter: Optional[str],
                            dataset_col_candidates: List[str], stage_col_candidates: List[str],
                            run_dir_col_candidates: List[str], best_col_candidates: List[str]) -> List[str]:
    dcol = find_col(df, dataset_col_candidates)
    scol = find_col(df, stage_col_candidates)
    rcol = find_col(df, run_dir_col_candidates)
    bcol = find_col(df, best_col_candidates)
    if dcol is None:
        raise RuntimeError(f"CSV missing dataset column; tried {dataset_col_candidates}")
    if rcol is None and bcol is None:
        raise RuntimeError(f"CSV missing both run_dir and best_weights columns; tried {run_dir_col_candidates} / {best_col_candidates}")
    rows = []
    for _, row in df.iterrows():
        if dataset_filter and dataset_filter not in str(row.get(dcol, "")):
            continue
        if stage_filter and scol:
            if stage_filter not in str(row.get(scol, "")):
                continue
        w = pick_weights_from_row(row, rcol, bcol)
        if w and os.path.exists(w):
            rows.append(w)
        if len(rows) >= k:
            break
    if len(rows) < k:
        print(f"[WARN] Only found {len(rows)} weights for filter '{dataset_filter}' (stage='{stage_filter}')")
    return rows


def _to_float(x, dv=-1.0):
    try:
        return float(x)
    except Exception:
        return dv


def _extract_ultra_metrics_and_speed(res) -> Dict[str, float]:
    """Extracts metrics/speed from various Ultralytics return shapes."""
    precision = recall = map50 = map75 = map50_95 = None
    speed_ms = None

    for obj in (res, getattr(res, 'metrics', None)):
        if obj is None: 
            continue
        try:
            sp = getattr(obj, 'speed', None)
            if isinstance(sp, dict) and 'inference' in sp:
                speed_ms = float(sp['inference'])
                break
            if isinstance(sp, (list, tuple)) and len(sp) >= 2:
                speed_ms = float(sp[1])
                break
        except Exception:
            pass

    mobj = getattr(res, 'metrics', None)
    if mobj is not None:
        precision = getattr(mobj, 'precision', None)
        recall    = getattr(mobj, 'recall', None)
        map50     = getattr(mobj, 'map50', None)
        map75     = getattr(mobj, 'map75', None)
        map50_95  = getattr(mobj, 'map', None)

    if any(v is None for v in (precision, recall, map50, map50_95)):
        try:
            mr = res.mean_results()  # DetMetrics
            if isinstance(mr, (list, tuple)) and len(mr) >= 4:
                precision = precision if precision is not None else mr[0]
                recall    = recall    if recall    is not None else mr[1]
                map50     = map50     if map50     is not None else mr[2]
                map50_95  = map50_95  if map50_95  is not None else mr[3]
        except Exception:
            pass
        try:
            rd = res.results_dict()
            if map75 is None:
                map75 = rd.get("metrics/mAP75(B)", rd.get("mAP75(B)", rd.get("map75", None)))
            precision = precision if precision is not None else rd.get("metrics/precision(B)", rd.get("precision", None))
            recall    = recall    if recall    is not None else rd.get("metrics/recall(B)",    rd.get("recall", None))
            map50     = map50     if map50     is not None else rd.get("metrics/mAP50(B)",    rd.get("map50", None))
            map50_95  = map50_95  if map50_95  is not None else rd.get("metrics/mAP50-95(B)", rd.get("map50_95", rd.get("map5095", None)))
        except Exception:
            pass

    if speed_ms is None: speed_ms = -1.0
    return {
        "precision": _to_float(precision),
        "recall":    _to_float(recall),
        "map50":     _to_float(map50),
        "map75":     _to_float(map75),
        "map50_95":  _to_float(map50_95),
        "ms_per_image": _to_float(speed_ms),
    }


def _run_cocoeval(coco_plug: str, data_yaml: str, split: str, pred_json: str, out_dir: Path) -> Dict[str, float]:
    """Run cocoeval_plug.py and parse any produced summary CSV for AP50/75/50-95."""
    out_dir = ensure_dir(out_dir)
    cmd = [
        sys.executable, coco_plug,
        "--data", data_yaml,
        "--split", split,
        "--pred", pred_json,
        "--out-dir", str(out_dir)
    ]
    print("[COCOEVAL]", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True, stdout=sys.stdout, stderr=sys.stderr)
    except subprocess.CalledProcessError as e:
        print(f"[WARN] cocoeval_plug failed: {e}")
        return {}

    # Find a CSV with map columns
    csv_candidates = sorted(glob.glob(str(out_dir / "*.csv"))) + sorted(glob.glob(str(out_dir / "**/*.csv"), recursive=True))
    for cpath in csv_candidates[::-1]:  # check newest last in list
        try:
            df = pd.read_csv(cpath)
            # Try modern column names first
            col_map50_95 = next((c for c in ["map5095","map50_95","mAP50-95(B)","AP","mAP50-95"] if c in df.columns), None)
            col_map50    = next((c for c in ["map50","mAP50(B)","AP50"] if c in df.columns), None)
            col_map75    = next((c for c in ["map75","mAP75(B)","AP75"] if c in df.columns), None)
            if col_map50_95 or col_map50 or col_map75:
                row = df.tail(1).iloc[0]
                return {
                    "map50_95": _to_float(row.get(col_map50_95, None)),
                    "map50":    _to_float(row.get(col_map50, None)),
                    "map75":    _to_float(row.get(col_map75, None)),
                }
        except Exception:
            continue
    print("[WARN] Could not parse COCO summary CSV; leaving COCO metrics empty.")
    return {}


def run_val_and_coco(model_path: str, data_yaml: str, split: str, imgsz: int, device: str, iou: float,
                     conf: float, batch: int, outdir: Path, coco_plug: Optional[str]) -> Dict[str, float]:
    model = YOLO(model_path)
    res = model.val(data=data_yaml, split=split, imgsz=imgsz, device=device,
                    iou=iou, conf=conf, batch=batch, save_json=True,
                    project=str(outdir),
                    name=f"{Path(model_path).stem}__on_{Path(data_yaml).parent.name}_{split}")
    ultra = _extract_ultra_metrics_and_speed(res)

    # Predictions path (Ultralytics default)
    save_dir = Path(getattr(res, "save_dir", outdir))
    pred_json = save_dir / "predictions.json"

    coco_metrics = {}
    if coco_plug and os.path.isfile(coco_plug) and pred_json.exists():
        coco_out = save_dir / "cocoeval"
        coco_metrics = _run_cocoeval(coco_plug, data_yaml, split, str(pred_json), coco_out)

    # Merge: prefer COCO's map50/map75/map50_95 if present
    merged = dict(ultra)
    for k in ("map50","map75","map50_95"):
        if k in coco_metrics and not math.isnan(coco_metrics[k]):
            merged[k] = coco_metrics[k]

    dy = read_yaml(data_yaml)
    split_path = dy.get(split, None)
    n_images = -1
    if split_path and os.path.exists(split_path):
        if os.path.isfile(split_path):
            n_images = sum(1 for _ in open(split_path, "r"))
        else:
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
            n_images = sum(1 for _, __, files in os.walk(split_path) for fn in files if os.path.splitext(fn)[1].lower() in exts)

    merged.update({
        "n_images": int(n_images),
        "save_dir": str(save_dir),
    })
    return merged


def fmt_mean_std(vals: List[float], nd: int = 6) -> str:
    if not vals:
        return "nan±nan"
    m = mean(vals)
    s = pstdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.{nd}f}±{s:.{nd}f}"


def aggregate(rows: List[Dict[str, float]]) -> Dict[str, str]:
    keys = ["precision", "recall", "map50", "map75", "map50_95", "ms_per_image"]
    agg = {}
    for k in keys:
        vs = [r.get(k, float("nan")) for r in rows if isinstance(r.get(k), (int, float)) and not math.isnan(r.get(k))]
        agg[k] = fmt_mean_std(vs, nd=6)
    n_vals = [r.get("n_images", -1) for r in rows if isinstance(r.get("n_images"), int)]
    agg["n_images"] = max(n_vals) if n_vals else -1
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-csv", required=True)
    ap.add_argument("--optical-filter", required=True)
    ap.add_argument("--thermal-filter", required=True)
    ap.add_argument("--stage-filter", default=None)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--optical-data", required=True)
    ap.add_argument("--thermal-data", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="runs/cross_modal_fromcsv_top3")
    ap.add_argument("--split", default="test", choices=["val", "test", "train"])
    ap.add_argument("--coco-plug", default="scripts/cocoeval_plug.py", help="path to cocoeval_plug.py")
    args = ap.parse_args()

    outdir = ensure_dir(Path(args.out))
    df = pd.read_csv(args.summary_csv)

    dataset_cols = ["dataset", "train_dataset", "tag", "data_yaml"]
    stage_cols   = ["stage"]
    run_dir_cols = ["run_dir"]
    best_cols    = ["best_weights", "weights"]

    optical_weights = collect_first_k_weights(df, args.k, args.optical_filter, args.stage_filter,
                                              dataset_cols, stage_cols, run_dir_cols, best_cols)
    thermal_weights = collect_first_k_weights(df, args.k, args.thermal_filter, args.stage_filter,
                                              dataset_cols, stage_cols, run_dir_cols, best_cols)
    if not optical_weights:
        print("[ERROR] Could not find any optical weights from CSV.", file=sys.stderr); sys.exit(1)
    if not thermal_weights:
        print("[ERROR] Could not find any thermal weights from CSV.", file=sys.stderr); sys.exit(1)

    print("[INFO] Optical weights (first K by CSV order):")
    for w in optical_weights: print("  -", w)
    print("[INFO] Thermal weights (first K by CSV order):")
    for w in thermal_weights: print("  -", w)

    th_on_opt_rows = []
    th_out = ensure_dir(outdir / "thermal_on_optical_fromcsv")
    for w in thermal_weights:
        print(f"[EVAL] THERMAL->OPTICAL | {w}")
        r = run_val_and_coco(w, args.optical_data, args.split, args.imgsz, args.device, args.iou, args.conf, args.batch, th_out, args.coco_plug)
        r.update({"setup":"THERMAL->OPTICAL","model_weights":w,"data_yaml":args.optical_data,"split":args.split,"imgsz":args.imgsz})
        th_on_opt_rows.append(r)

    opt_on_th_rows = []
    opt_out = ensure_dir(outdir / "optical_on_thermal_fromcsv")
    for w in optical_weights:
        print(f"[EVAL] OPTICAL->THERMAL | {w}")
        r = run_val_and_coco(w, args.thermal_data, args.split, args.imgsz, args.device, args.iou, args.conf, args.batch, opt_out, args.coco_plug)
        r.update({"setup":"OPTICAL->THERMAL","model_weights":w,"data_yaml":args.thermal_data,"split":args.split,"imgsz":args.imgsz})
        opt_on_th_rows.append(r)

    agg_th_on_opt = aggregate(th_on_opt_rows)
    agg_opt_on_th = aggregate(opt_on_th_rows)

    csv_path = outdir / "cross_modal_summary_fromcsv.csv"
    with open(csv_path, "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["setup","model_weights","data_yaml","split","imgsz","precision","recall","map50","map75","map50_95","ms_per_image","n_images","save_dir"])
        for r in th_on_opt_rows + opt_on_th_rows:
            wcsv.writerow([r.get("setup"), r.get("model_weights"), r.get("data_yaml"), r.get("split"), r.get("imgsz"),
                           f"{r['precision']:.6f}", f"{r['recall']:.6f}", f"{r['map50']:.6f}", f"{r['map75']:.6f}",
                           f"{r['map50_95']:.6f}", f"{r['ms_per_image']:.3f}", r.get("n_images",-1), r.get("save_dir","")])
        wcsv.writerow([])
        wcsv.writerow(["SETUP","precision(mean±std)","recall(mean±std)","map50(mean±std)","map75(mean±std)","map50_95(mean±std)","ms_per_image(mean±std)","n_images"])
        wcsv.writerow(["THERMAL->OPTICAL",agg_th_on_opt["precision"],agg_th_on_opt["recall"],agg_th_on_opt["map50"],agg_th_on_opt["map75"],agg_th_on_opt["map50_95"],agg_th_on_opt["ms_per_image"],agg_th_on_opt["n_images"]])
        wcsv.writerow(["OPTICAL->THERMAL",agg_opt_on_th["precision"],agg_opt_on_th["recall"],agg_opt_on_th["map50"],agg_opt_on_th["map75"],agg_opt_on_th["map50_95"],agg_opt_on_th["ms_per_image"],agg_opt_on_th["n_images"]])

    json_path = outdir / "cross_modal_summary_fromcsv.json"
    with open(json_path, "w") as jf:
        json.dump({
            "thermal_on_optical":{"per_model":th_on_opt_rows,"aggregate_mean_std":agg_th_on_opt},
            "optical_on_thermal":{"per_model":opt_on_th_rows,"aggregate_mean_std":agg_opt_on_th},
            "args": vars(args),
            "csv_path": str(csv_path),
        }, jf, indent=2)

    print(f"[OK] Wrote CSV: {csv_path}")
    print(f"[OK] Wrote JSON: {json_path}")

if __name__ == "__main__":
    main()

