#!/usr/bin/env python3
"""
YOLOv10 two-phase pipeline (Ultralytics API) with Precision/Recall in CSV.

- HPO: small grid, seed=42; records mAP50-95 + Precision (mp) + Recall (mr).
- Final: multi-seed; evaluates by generating predictions.json (Ultralytics save_json)
         then runs cocoeval_plug.py in --pred (fallback --predictions). Even if the
         plug fails, Ultralytics metrics are written so CSV never has NaNs.

CSV columns now include: precision, recall + their mean/std in FINAL_SUMMARY.
"""
import argparse, csv, subprocess, sys
from pathlib import Path
from datetime import datetime

try:
    import numpy as np
except Exception:
    np = None

from ultralytics import YOLO

HDR = ["dataset","model","stage","trial","seed","run_dir","hyp_yaml",
       "precision","recall","map5095","map50","map75","best_weights","predictions_json","seeds",
       "map5095_mean","map5095_std","map50_mean","map50_std","map75_mean","map75_std",
       "precision_mean","precision_std","recall_mean","recall_std"]

def ensure(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True); return p

def ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def tag(p: str) -> str:
    return Path(p).stem.replace(".pt","").replace(".yaml","")

def write(csv_path: Path, row: dict):
    exists = csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HDR)
        if not exists: w.writeheader()
        w.writerow(row)

def ull_metrics(model: YOLO, data, split, imgsz, device, save_json=False, project=None, name=None):
    """
    Run Ultralytics val() and return (precision, recall, map5095, map50, map75).
    Robust across UL versions: prefers m.box.* but falls back to results_dict.
    """
    m = model.val(data=data, split=split, imgsz=imgsz, device=device,
                  save_json=save_json, project=project, name=name)

    # Preferred attributes (newer UL objects)
    box = getattr(m, "box", None)
    mp = getattr(box, "mp", None)
    mr = getattr(box, "mr", None)
    map5095 = getattr(box, "map", None)
    map50   = getattr(box, "map50", None)
    map75   = getattr(box, "map75", None)

    # Fallback: results_dict keys (present broadly across versions)
    try:
        d = getattr(m, "results_dict", {}) or {}
        if mp is None:
            mp = d.get("metrics/precision(B)")
        if mr is None:
            mr = d.get("metrics/recall(B)")
        if map5095 is None:
            map5095 = d.get("metrics/mAP50-95(B)")
        if map50 is None:
            map50 = d.get("metrics/mAP50(B)")
        if map75 is None:
            # Not always present; leave None if missing
            map75 = d.get("metrics/mAP75(B)")
    except Exception:
        pass

    return mp, mr, map5095, map50, map75

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hpo-epochs", type=int, default=10)
    ap.add_argument("--grid-json", type=str, default="")
    ap.add_argument("--hpo-seed", type=int, default=42)
    ap.add_argument("--final-epochs", type=int, default=150)
    ap.add_argument("--final-seeds", nargs="+", type=int, default=[42,1337,2025])
    ap.add_argument("--project", type=str, required=True)
    ap.add_argument("--out-csv", type=str, default="")
    ap.add_argument("--hparams-dir", type=str, default="best_hparams")
    ap.add_argument("--split", type=str, default="test", choices=["train","val","test"])
    ap.add_argument("--cocoeval", type=str, default=str(Path(__file__).resolve().parent / "cocoeval_plug.py"))
    args = ap.parse_args()

    proj = ensure(Path(args.project).resolve())
    best_dir = ensure(proj / args.hparams_dir)
    csv_path = Path(args.out_csv) if args.out_csv else (proj / "summary.csv")

    # HPO grid, selected from previous runs
    if args.grid_json:
        import json; grid = json.load(open(args.grid_json,"r"))
    else:
        grid = [
            dict(lr0=0.01, lrf=0.2, momentum=0.937, weight_decay=5e-4, warmup_epochs=3.0, warmup_momentum=0.8, box=7.5, cls=0.5),
            dict(lr0=0.005, lrf=0.2, momentum=0.94,  weight_decay=5e-4, warmup_epochs=2.0, warmup_momentum=0.7, box=7.5, cls=0.5),
            dict(lr0=0.02, lrf=0.1, momentum=0.90,  weight_decay=5e-5, warmup_epochs=1.0, warmup_momentum=0.5, box=5.0, cls=0.7),
        ]

    import yaml

    for data_yaml in args.datasets:
        dpath = Path(data_yaml); assert dpath.exists(), f"Dataset not found: {dpath}"
        dkey = dpath.parent.name

        for mpath in args.models:
            mtag = tag(mpath)

            # Phase A: HPO
            best_hp, best_score = None, float("-inf")
            for i, hp in enumerate(grid, 1):
                run = f"{dkey}__{mtag}__V10_HPO_{ts()}"
                model = YOLO(mpath)
                model.train(data=str(dpath), epochs=args.hpo_epochs, imgsz=args.imgsz, device=args.device,
                            batch=args.batch, workers=args.workers, seed=args.hpo_seed, project=str(proj), name=run,
                            **hp)
                try:
                    mp, mr, map5095, _, _ = ull_metrics(model, str(dpath), "val", args.imgsz, args.device)
                except Exception as e:
                    print("[warn] HPO val() failed:", e); mp=mr=map5095=float("nan")
                if map5095 == map5095 and map5095 > best_score:
                    best_score, best_hp = map5095, hp

                write(csv_path, dict(dataset=f"{dkey}_data", model=mtag, stage="HPO",
                     trial=f"{float(i):.1f}", seed=f"{float(args.hpo_seed):.1f}", run_dir=str(proj/run),
                     hyp_yaml="", precision=f"{mp:.6f}" if mp==mp else "", recall=f"{mr:.6f}" if mr==mr else "",
                     map5095=f"{map5095:.6f}" if map5095==map5095 else "", map50="", map75="",
                     best_weights="", predictions_json="", seeds="",
                     map5095_mean="", map5095_std="", map50_mean="", map50_std="", map75_mean="", map75_std="",
                     precision_mean="", precision_std="", recall_mean="", recall_std=""))

            if best_hp is None: best_hp = grid[0]
            best_yaml = best_dir / f"{dkey}__{mtag}__best.yaml"
            with open(best_yaml, "w") as f: yaml.safe_dump(best_hp, f, sort_keys=False)

            # Phase B: Final
            agg = {"map5095":[], "map50":[], "map75":[], "precision":[], "recall":[]}
            for idx, s in enumerate(args.final_seeds, 1):
                run = f"{dkey}__{mtag}__V10_FINAL_seed{s}_{ts()}"
                model = YOLO(mpath)
                model.train(data=str(dpath), epochs=args.final_epochs, imgsz=args.imgsz, device=args.device,
                            batch=args.batch, workers=args.workers, seed=int(s), project=str(proj), name=run,
                            **best_hp)
                best_pt = (proj/run/"weights"/"best.pt")
                if not best_pt.exists():
                    cands = list((proj/run).rglob("best.pt"))
                    if cands: best_pt = cands[0]

                eval_dir = ensure(proj / "eval" / run)
                pred_json = eval_dir / "ultra_val" / "predictions.json"
                mp_ul = mr_ul = map5095_ul = map50_ul = map75_ul = None
                try:
                    model_eval = YOLO(str(best_pt)) if best_pt.exists() else YOLO(mpath)
                    mp_ul, mr_ul, map5095_ul, map50_ul, map75_ul = ull_metrics(
                        model_eval, str(dpath), args.split, args.imgsz, args.device, True, str(eval_dir), "ultra_val"
                    )
                except Exception as e:
                    print("[warn] Ultralytics save_json failed:", e)

                # Call cocoeval_plug in predictions-mode
                plug = Path(args.cocoeval).resolve()
                def _plug(flag):
                    cmd = [sys.executable, str(plug), "--data", str(dpath), "--split", str(args.split), flag, str(pred_json), "--out-dir", str(eval_dir)]
                    print("=== Running:", " ".join(cmd)); subprocess.run(cmd, check=True, text=True)
                try:
                    _plug("--pred")
                except subprocess.CalledProcessError as e1:
                    print("[warn] plug --pred failed:", e1)
                    try: _plug("--predictions")
                    except subprocess.CalledProcessError as e2: print("[warn] plug --predictions failed:", e2)

                # Read plug metrics if present; P/R from Ultralytics
                map5095 = map50 = map75 = ""
                try:
                    import pandas as pd
                    # Prefer the compact 'summary.csv' if present
                    p1 = eval_dir / "summary.csv"
                    p2 = eval_dir / f"coco_eval_summary_{args.split}.csv"
                    if p1.exists():
                        df = pd.read_csv(p1)
                        if not df.empty:
                            r = df.iloc[0]
                            map5095 = r.get("map5095",""); map50 = r.get("map50",""); map75 = r.get("map75","")
                    elif p2.exists():
                        df = pd.read_csv(p2)
                        # Select the row that matches our predictions.json, else take last
                        if "predictions_json" in df.columns:
                            row = df[df["predictions_json"] == str(pred_json)]
                            if not row.empty:
                                r = row.iloc[0]
                            else:
                                r = df.iloc[-1]
                        else:
                            r = df.iloc[-1]
                        map5095 = r.get("map5095",""); map50 = r.get("map50",""); map75 = r.get("map75","")
                except Exception as e:
                    print("[warn] parse plug summary failed:", e)

                # Fall back to UL metrics if needed
                if not map5095 and map5095_ul is not None: map5095 = f"{float(map5095_ul):.6f}"
                if not map50   and map50_ul   is not None: map50   = f"{float(map50_ul):.6f}"
                if not map75   and map75_ul   is not None: map75   = f"{float(map75_ul):.6f}"
                precision = f"{float(mp_ul):.6f}" if mp_ul is not None else ""
                recall    = f"{float(mr_ul):.6f}" if mr_ul is not None else ""

                for k,v in [("map5095",map5095),("map50",map50),("map75",map75),("precision",precision),("recall",recall)]:
                    if f"{v}".strip():
                        try: agg[k].append(float(v))
                        except: pass

                write(csv_path, dict(dataset=f"{dkey}_data", model=mtag, stage="FINAL_SEED",
                     trial=f"{float(idx):.1f}", seed=f"{float(s):.1f}", run_dir=str(proj/run), hyp_yaml=str(best_yaml),
                     precision=precision, recall=recall, map5095=map5095, map50=map50, map75=map75,
                     best_weights=str(best_pt) if best_pt.exists() else "", predictions_json=str(pred_json), seeds="",
                     map5095_mean="", map5095_std="", map50_mean="", map50_std="", map75_mean="", map75_std="",
                     precision_mean="", precision_std="", recall_mean="", recall_std=""))

            def _m(x):
                try: return float(np.mean(x)) if (np and x) else float("nan")
                except Exception: return float("nan")
            def _s(x):
                try: return float(np.std(x, ddof=0)) if (np and x) else float("nan")
                except Exception: return float("nan")

            write(csv_path, dict(dataset=f"{dkey}_data", model=mtag, stage="FINAL_SUMMARY",
                 trial="", seed="", run_dir="", hyp_yaml=str(best_yaml), precision="", recall="",
                 map5095="", map50="", map75="", best_weights="", predictions_json="",
                 seeds="|".join(map(str, args.final_seeds)),
                 map5095_mean=f"{_m(agg['map5095']):.6f}", map5095_std=f"{_s(agg['map5095']):.6f}",
                 map50_mean=f"{_m(agg['map50']):.6f}",   map50_std=f"{_s(agg['map50']):.6f}",
                 map75_mean=f"{_m(agg['map75']):.6f}",   map75_std=f"{_s(agg['map75']):.6f}",
                 precision_mean=f"{_m(agg['precision']):.6f}", precision_std=f"{_s(agg['precision']):.6f}",
                 recall_mean=f"{_m(agg['recall']):.6f}",       recall_std=f"{_s(agg['recall']):.6f}"))

if __name__ == "__main__":
    main()
