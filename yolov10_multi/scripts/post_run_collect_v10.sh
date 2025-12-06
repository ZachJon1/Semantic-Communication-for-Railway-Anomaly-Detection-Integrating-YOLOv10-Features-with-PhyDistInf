#!/usr/bin/env bash
set -euo pipefail

# Post-run collector for YOLOv10 FINAL runs using predictions-mode evaluation.
# It will:
#  - Look for existing predictions at RUNS_DIR/eval/<tag>/ultra_val/predictions.json
#  - If missing, it will generate predictions via Ultralytics val(save_json=True)
#  - Then call cocoeval_plug.py in --predictions mode
#
# Usage:
#   scripts/post_run_collect_v10.sh "<runs_dir>" "<datasets_root>" [DEVICE] [SPLIT] [IMGSZ]
# Example:
#   scripts/post_run_collect_v10.sh "runs_v10/hpo_final" "datasets" 0 test 640

RUNS_DIR="${1:-runs_v10/hpo_final}"
DATASETS_ROOT="${2:-datasets}"
DEVICE="${3:-1}"
SPLIT="${4:-test}"
IMGSZ="${5:-640}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUG="${HERE}/cocoeval_plug.py"

EVAL_OUT="${RUNS_DIR}/eval"
WEIGHTS_OUT="${RUNS_DIR}/weights_v10"
mkdir -p "$EVAL_OUT" "$WEIGHTS_OUT"

shopt -s nullglob

# Symlink latest FINAL best.pt (convenience)
latest_final_dir="$(ls -dt ${RUNS_DIR}/*V10_FINAL_* 2>/dev/null | head -n 1 || true)"
if [[ -n "$latest_final_dir" && -f "${latest_final_dir}/weights/best.pt" ]]; then
  tag="$(basename "$latest_final_dir")"
  dataset_key="${tag%%__*}"
  ln -sfn "${latest_final_dir}/weights/best.pt" "${WEIGHTS_OUT}/${dataset_key}_best.pt"
  echo "  -> symlinked ${WEIGHTS_OUT}/${dataset_key}_best.pt"
fi

for fin in ${RUNS_DIR}/*V10_FINAL_* ; do
  [[ -d "$fin" ]] || continue
  tag="$(basename "$fin")"
  dataset_key="${tag%%__*}"
  dataset_yaml="${DATASETS_ROOT}/${dataset_key}/data.yaml"
  if [[ ! -f "$dataset_yaml" ]]; then
    echo "[warn] dataset yaml not found for ${dataset_key} at ${dataset_yaml}; skipping $tag"
    continue
  fi

  eval_dir="${EVAL_OUT}/${tag}"
  mkdir -p "$eval_dir"
  pred_json="${eval_dir}/ultra_val/predictions.json"

  if [[ ! -f "$pred_json" ]]; then
    best_pt="${fin}/weights/best.pt"
    if [[ ! -f "$best_pt" ]]; then
      echo "[warn] best.pt missing for $tag; skipping predictions gen"
      continue
    fi
    echo "Generating predictions via Ultralytics for: $tag"
    # One-shot Python to create predictions.json (predictions-mode)
    python - <<'PY' "$best_pt" "$dataset_yaml" "$SPLIT" "$IMGSZ" "$DEVICE" "$eval_dir"
from ultralytics import YOLO
import sys, pathlib
best, data, split, imgsz, device, out = sys.argv[1:]
imgsz = int(imgsz)
out = str(pathlib.Path(out))
m = YOLO(best)
m.val(data=data, split=split, imgsz=imgsz, device=device, save_json=True, project=out, name="ultra_val")
print("predictions.json created under", out)
PY
  fi

  if [[ -f "$pred_json" ]]; then
    echo "Evaluating with COCO plug (predictions-mode): $tag"
    python "$PLUG" \
      --data "$dataset_yaml" \
      --split "$SPLIT" \
      --predictions "$pred_json" \
      --out-dir "$eval_dir"
  else
    echo "[warn] predictions.json missing; skip plug for $tag"
  fi
done

echo "[post] done."