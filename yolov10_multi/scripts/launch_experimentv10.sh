#!/usr/bin/env bash
set -euo pipefail

############################################
# YOLOv10 multi-dataset launcher (HPO+Final)
# Uses Ultralytics API orchestrator.
# Runs all datasets, then ONE post-collect.
############################################

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORCH="${ORCH:-$HERE/train_yolov10_hpo_final.py}"
POST="${POST:-$HERE/post_run_collect_v10.sh}"
PYTHON_BIN="${PYTHON_BIN:-python}"

RUNS_DIR="${RUNS_DIR:-/home/zak/docker_shared/anomaly_paper/yolov10_multi/runs_v10/hpo_final}"

# Datasets
DATASETS=(
  "/home/zak/docker_shared/anomaly_paper/yolov9_multi/datasets/dataset_combined/data.yaml"
  "/home/zak/docker_shared/anomaly_paper/yolov9_multi/datasets/dataset_thermal/data.yaml"
  "/home/zak/docker_shared/anomaly_paper/yolov9_multi/datasets/dataset_optical/data.yaml"
)

# Models (Ultralytics supports yolov10n/s/m/l/x .pt or .yaml)
MODELS=(
  "/home/zak/docker_shared/anomaly_paper/yolov10_multi/weights/yolov10x.pt"
)

# Training knobs
IMGSZ="${IMGSZ:-640}"
DEVICE="${DEVICE:-1}"
BATCH="${BATCH:-16}"
WORKERS="${WORKERS:-8}"

# HPO + Final
HPO_EPOCHS="${HPO_EPOCHS:-20}"         # set 1 for smoke test
HPO_SEED="${HPO_SEED:-42}"
FINAL_EPOCHS="${FINAL_EPOCHS:-100}"    # set 1 for smoke test
FINAL_SEEDS=(${FINAL_SEEDS:-42 1337 2025})  # space separated

HPARAMS_DIR="${HPARAMS_DIR:-best_hparams}"
OUT_CSV="${OUT_CSV:-${RUNS_DIR}/summary.csv}"

# Sanity
[[ -f "$ORCH" ]] || { echo "Orchestrator not found: $ORCH"; exit 1; }
[[ -x "$POST" ]] || chmod +x "$POST"
mkdir -p "$RUNS_DIR"

echo "[cfg] Orchestrator: $ORCH"
echo "[cfg] Runs dir:     $RUNS_DIR"
echo "[cfg] Models:       ${MODELS[*]}"
echo "[cfg] Datasets:     ${#DATASETS[@]} items"

MODEL_ARGS=()
for m in "${MODELS[@]}"; do MODEL_ARGS+=("$m"); done

# Launch per dataset
for DATA_YAML in "${DATASETS[@]}"; do
  if [[ ! -f "$DATA_YAML" ]]; then
    echo "[warn] dataset yaml not found, skipping: $DATA_YAML"
    continue
  fi

  echo
  echo "=== Launching on dataset: $DATA_YAML ==="
  "$PYTHON_BIN" "$ORCH" \
    --models "${MODEL_ARGS[@]}" \
    --datasets "$DATA_YAML" \
    --imgsz "$IMGSZ" \
    --device "$DEVICE" \
    --batch "$BATCH" \
    --workers "$WORKERS" \
    --hpo-epochs "$HPO_EPOCHS" \
    --hpo-seed "$HPO_SEED" \
    --final-epochs "$FINAL_EPOCHS" \
    --final-seeds "${FINAL_SEEDS[@]}" \
    --project "$RUNS_DIR" \
    --out-csv "$OUT_CSV" \
    --hparams-dir "$HPARAMS_DIR" \
    --split "test"
done

# ONE post-collect at the end (evaluates all V10_FINAL_* under RUNS_DIR)
echo
echo "=== Post-collect + COCOeval (single pass) ==="
DEFAULT_DSETS_ROOT="$(dirname "$(dirname "${DATASETS[0]}")")"
DSETS_ROOT="${DATASETS_ROOT:-$DEFAULT_DSETS_ROOT}"
echo "[post] Using datasets root: $DSETS_ROOT"

bash "$POST" "$RUNS_DIR" "$DSETS_ROOT" "$DEVICE" "test" "$IMGSZ"

echo
echo "[done] YOLOv10 multi-dataset run complete."