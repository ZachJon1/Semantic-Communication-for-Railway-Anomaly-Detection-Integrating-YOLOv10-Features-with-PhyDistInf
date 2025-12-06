#!/usr/bin/env bash
set -euo pipefail

# launch_cross_modal.sh
# ---------------------
# Wrapper to launch the cross-modal zero-shot evaluation with sensible defaults.
#
# Usage:
#   scripts/launch_cross_modal.sh [runs_dir] [datasets_dir]
#
# Example:
#   scripts/launch_cross_modal.sh runs/hpo_final datasets

RUNS_DIR="${1:-runs_v10/hpo_final}"
DATASETS_DIR="${2:-datasets}"
PY_BIN="${PYTHON_BIN:-python}"
EVAL_SCRIPT="scripts/cross_modal_zero_shot.py"

# Auto-pick latest summary CSV under runs_dir if none provided
SUMMARY_CSV="$(ls -1t "$RUNS_DIR"/summary.csv 2>/dev/null | head -n1 || true)"
if [[ -z "$SUMMARY_CSV" ]]; then
  echo "!! No summary CSV found in $RUNS_DIR"
  exit 1
fi

# Auto-discover optical/thermal yaml
OPTICAL_DATA="$(find "$DATASETS_DIR" -type f -path "*/dataset_*optical*/data.yaml" | sort | head -n1)"
THERMAL_DATA="$(find "$DATASETS_DIR" -type f -path "*/dataset_*thermal*/data.yaml" | sort | head -n1)"
if [[ -z "$OPTICAL_DATA" || -z "$THERMAL_DATA" ]]; then
  echo "!! Could not find optical/thermal data.yaml under $DATASETS_DIR"
  exit 1
fi

OUT_DIR="runs/cross_modal_fromcsv_top3"
mkdir -p "$OUT_DIR"

echo "[CFG] Runs dir     : $RUNS_DIR"
echo "[CFG] Summary CSV  : $SUMMARY_CSV"
echo "[CFG] Optical data : $OPTICAL_DATA"
echo "[CFG] Thermal data : $THERMAL_DATA"
echo "[CFG] Out dir      : $OUT_DIR"

exec "$PY_BIN" "$EVAL_SCRIPT" \
  --summary-csv "$SUMMARY_CSV" \
  --optical-filter "dataset_optical_data" \
  --thermal-filter "dataset_thermal_data" \
  --stage-filter "FINAL_SEED" \
  --k 3 \
  --optical-data "$OPTICAL_DATA" \
  --thermal-data "$THERMAL_DATA" \
  --imgsz 640 \
  --device 0 \
  --split test \
  --out "$OUT_DIR"
