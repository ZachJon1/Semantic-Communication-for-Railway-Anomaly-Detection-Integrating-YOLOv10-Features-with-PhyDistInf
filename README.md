# PhyDNN Extended (PhyDistInf)
Experiments and utilities for the PhyDistInf approach to distributed neural network inference, including training, benchmarking, and result aggregation.

## Requirements and Setup
- Python 3.11 with CUDA-capable GPU (tested with CUDA 11.8/PyTorch 2.1).
- Conda environment file: `PhyDistInf/environment_phydistinf.yml`.
- Quick start:
  ```bash
  conda env create -f PhyDistInf/environment_phydistinf.yml
  conda activate phydistinf
  cd PhyDistInf
  ```
  Run all PhyDistInf commands from inside `PhyDistInf/` so the relative paths in the configs resolve correctly.

## Repository Layout
- `PhyDistInf/` – core training code, configs, and benchmarks.
- `feature_tensors/` – pre-extracted YOLOv10 features used by feature configs.
- `yolov10_multi/datasets/` – expected location for railway YOLO-format datasets.
- `scripts/` – plotting/analysis helpers.
- `evaluate.py` (repo root) – collates metrics from experiment outputs.

## Datasets and Weights
- **CIFAR-10/100**: downloaded automatically to `dataset/cifar10` or `dataset/cifar100`.
- **Pre-trained CIFAR weights** (optional): place files at `PhyDistInf/resource/cifar_pretrained/<dataset>/<model>.pth` (models match the config `model` value such as `resnet20`, `resnet56`, etc.).
- **Railway data**: expects YOLO-format splits under `yolov10_multi/datasets/{dataset_optical|dataset_thermal|dataset_combined}/{train,valid,test}/images` with matching `labels` directories and a `data.yaml` in each dataset folder. Adjust `railway_*` options in the configs if your layout differs.
- **Feature tensor experiments**: `.npz` archives with `features`, `labels`, and `paths` keys in `feature_tensors/<modality>/{train,val,test}.npz` (default `feature_dataset_root` is `../feature_tensors`).
- Outputs go to the `output/` path specified in each config and contain `training_data.json`, `measures.json`, and (optionally) `model.pth`.

## YOLO Training + Feature Extraction
- Train YOLOv10 baselines (from `yolov10_multi/`):
  ```bash
  cd yolov10_multi
  python scripts/train_yolov10_baseline.py --dataset optical --weights weights/yolov10x.pt \
         --epochs 150 --imgsz 640 --batch 16 --device 0
  # datasets: optical | thermal | combined; best weights land in runs_v10/baseline/<run>/weights/best.pt
  ```
- Extract feature tensors for PhyDistInf (repeat for train/val/test):
  ```bash
  cd yolov10_multi
  python scripts/extract_yolo_features.py --dataset optical --split train \
         --weights runs_v10/baseline/optical__baseline__*/weights/best.pt \
         --imgsz 640 --batch 16 --layer-index 10 --pool mean \
         --out ../feature_tensors/optical/train.npz
  ```
  Replace the glob with your actual run folder; run again for `--split val` and `--split test` writing to the matching `.npz` paths used by the feature configs.

## Run a Single Experiment (training + evaluation)
1) Activate the env and `cd PhyDistInf`.
2) Pick a config from `configs/` (e.g., `configs/base_experiment_resnet20.json` for CIFAR-10 or `configs/yolo_features_optical.json` for feature tensors).
3) Launch training/evaluation:
   ```bash
   python PhyDistInf.py configs/base_experiment_resnet20.json
   ```
   - Config fields (see `json_documentation.md`) set PSNR, dataset, model, codebook settings, pruning schedule, and output directory.
   - To resume/fine-tune, set `pretrained_weights_path` in the config to an existing `model.pth`.
   - Results and metrics are written to the config’s `output_dir`.
   - YOLO feature example:
     ```bash
     python PhyDistInf.py configs/yolo_features_optical.json
     ```

## Benchmarks and Sweeps
- **Latency/power benchmarks** (Jetson-targeted): 
  ```bash
  python benchmark.py --config configs/base_experiment_resnet20.json --method PhyDistInf
  ```
  `--method` options: `EC`, `SC`, `BF-1`, `BF-2`, `PhyDistInf`. The default script logs inference time (and power via `jtop`); if you are not on a Jetson, set `save_power=False` inside `benchmark.py` before running. `run_benchmark.sh` shows the full set used in the paper.
- **Parameter sweeps**: utilities under `scripts/` (run from `PhyDistInf/`):
  - PSNR sweep: `python scripts/run_psnr_sweep.py --config configs/yolo_features_optical.json --psnrs 12 16 20`
  - Beta sweep: `python scripts/run_beta_sweep.py --config ...`
  - Embedding sweep: `python scripts/run_embedding_sweep.py --config ...`
  - Rayleigh SNR sweep: `python scripts/run_rayleigh_snr_sweep.py --config ...`
  Each script copies the base config, tweaks the target parameter, and launches `PhyDistInf.py` for each setting.

## Summarize Results
After experiments finish, aggregate their `measures.json` files from `output/*/`:
```bash
# from repo root or any directory
python evaluate.py --measures PhyDistInf/output/base_experiment_resnet20/measures.json \
                   PhyDistInf/output/yolo_features_optical/measures.json \
                   --out-csv results_summary.csv
```
This prints a table of accuracy/latency/bit-efficiency and optionally saves a CSV.

## Plotting
Plot helpers live in `scripts/` (repo root). Example:
```bash
python scripts/plot_tradeoff.py --summary results_summary.csv --out plots/tradeoff.png
```
Use these scripts with the CSV produced by `evaluate.py` or with the provided `baseline_results/` data.
