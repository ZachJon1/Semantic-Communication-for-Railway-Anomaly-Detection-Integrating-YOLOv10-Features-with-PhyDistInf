#!/usr/bin/env python3
"""
Extract intermediate YOLOv10 feature tensors for downstream PhyDistInf training.

The script hooks into a specified module (default: PSA block, index 10) and
records pooled feature vectors for every image in the requested split,
storing <features, labels, image_paths> inside a NumPy archive (.npz).

Labels follow the binary convention used throughout this project:
    0 -> defect
    1 -> no defect
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from ultralytics import YOLO

WORKSPACE = Path(__file__).resolve().parents[1]
DATASETS = {
    "optical": WORKSPACE / "datasets" / "dataset_optical",
    "thermal": WORKSPACE / "datasets" / "dataset_thermal",
    "combined": WORKSPACE / "datasets" / "dataset_combined",
}


def letterbox_image(img: np.ndarray, new_size: int = 640, stride: int = 32) -> np.ndarray:
    """
    Resize image while keeping aspect ratio and adding symmetric padding, similar to Ultralytics LetterBox.
    """
    shape = img.shape[:2]
    r = min(new_size / shape[0], new_size / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    pad_w, pad_h = new_size - new_unpad[0], new_size - new_unpad[1]
    pad_w /= 2
    pad_h /= 2
    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))
    resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded


class RailwayImageDataset(Dataset):
    SPLIT_MAP = {"val": "valid", "validation": "valid"}

    def __init__(self, dataset_dir: Path, split: str, imgsz: int):
        self.dataset_dir = dataset_dir
        split_dir = self.SPLIT_MAP.get(split, split)
        self.images_dir = dataset_dir / split_dir / "images"
        self.labels_dir = dataset_dir / split_dir / "labels"
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Missing images dir: {self.images_dir}")
        self.paths = sorted(
            p for p in self.images_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        if not self.paths:
            raise RuntimeError(f"No images found under {self.images_dir}")
        self.imgsz = imgsz

    def __len__(self) -> int:
        return len(self.paths)

    def _load_label(self, img_path: Path) -> int:
        """
        Returns 0 if any class-0 annotation is present, else 1.
        """
        label_path = self.labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            return 1
        with open(label_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                cls_id = int(float(line.split()[0]))
                if cls_id == 0:
                    return 0
        return 1

    def _preprocess(self, img_path: Path) -> torch.Tensor:
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Failed to load image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        lb_img = letterbox_image(img, self.imgsz, stride=32)
        tensor = torch.from_numpy(lb_img).permute(2, 0, 1).float() / 255.0
        return tensor

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        path = self.paths[idx]
        tensor = self._preprocess(path)
        label = self._load_label(path)
        return tensor, label, path.as_posix()


def resolve_dataset(name: str) -> Path:
    key = name.lower()
    if key not in DATASETS:
        raise ValueError(f"Unsupported dataset '{name}'. Choose from {list(DATASETS.keys())}")
    dataset_dir = DATASETS[key]
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    return dataset_dir


def get_target_module(model: YOLO, layer_index: int):
    detector = model.model
    module_list = detector.model
    if layer_index < 0 or layer_index >= len(module_list):
        raise ValueError(f"layer_index {layer_index} is out of range for model with {len(module_list)} layers.")
    return module_list[layer_index]


def extract_features(
    model: YOLO,
    dataloader: DataLoader,
    device: torch.device,
    layer_index: int,
    pool: str = "mean",
) -> Dict[str, np.ndarray]:
    detector = model.model.to(device).eval()
    target_module = get_target_module(model, layer_index)
    captured: List[torch.Tensor] = []

    def hook_fn(_, __, output):
        captured.append(output.detach().cpu())

    hook = target_module.register_forward_hook(hook_fn)
    feature_list = []
    label_list = []
    path_list = []

    with torch.no_grad(), torch.cuda.amp.autocast(enabled=device.type == "cuda"):
        for batch in tqdm(dataloader, desc="Extracting features"):
            images, labels, paths = batch
            images = images.to(device)
            captured.clear()
            _ = detector(images)
            if not captured:
                raise RuntimeError("Hook did not capture any activations. Check layer_index.")
            feats = captured[-1]
            if pool == "mean":
                feats = feats.mean(dim=(2, 3))
            elif pool == "max":
                feats = feats.amax(dim=(2, 3))
            else:
                feats = feats.flatten(1)
            feature_list.append(feats.cpu())
            label_list.append(labels.clone())
            path_list.extend(paths)

    hook.remove()
    features = torch.cat(feature_list, dim=0).numpy()
    labels = torch.cat(label_list, dim=0).numpy()
    return {
        "features": features,
        "labels": labels,
        "paths": np.array(path_list),
        "layer_index": layer_index,
        "pool": pool,
        "feature_dim": features.shape[1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract YOLOv10 feature tensors for defect/no-defect classification.")
    parser.add_argument("--dataset", choices=DATASETS.keys(), required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--weights", type=str, required=True, help="Path to YOLO checkpoint (e.g., best.pt).")
    parser.add_argument("--device", type=str, default="0", help="CUDA device index or 'cpu'.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--layer-index", type=int, default=10, help="Index within model.model (default: PSA block).")
    parser.add_argument("--pool", choices=["mean", "max", "flat"], default="mean")
    parser.add_argument("--out", type=str, required=True, help="Output .npz file to write features into.")
    args = parser.parse_args()

    dataset_dir = resolve_dataset(args.dataset)
    weights_path = Path(args.weights).expanduser().resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    device = torch.device(f"cuda:{args.device}" if args.device != "cpu" and torch.cuda.is_available() else args.device)
    ds = RailwayImageDataset(dataset_dir, args.split, args.imgsz)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=device.type == "cuda")

    model = YOLO(str(weights_path))
    data = extract_features(model, loader, torch.device(device), args.layer_index, args.pool)

    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, features=data["features"], labels=data["labels"], paths=data["paths"])

    metadata = {
        "dataset": args.dataset,
        "split": args.split,
        "weights": weights_path.as_posix(),
        "layer_index": args.layer_index,
        "pool": args.pool,
        "feature_dim": data["feature_dim"],
        "imgsz": args.imgsz,
        "batch": args.batch,
        "sample_count": int(data["features"].shape[0]),
    }
    meta_path = out_path.with_suffix(".json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[INFO] Saved features to {out_path} ({metadata['sample_count']} samples, dim={metadata['feature_dim']}).")


if __name__ == "__main__":
    main()
