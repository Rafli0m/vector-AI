"""PyTorch dataset and balanced sampler utilities for multi-crop multi-head training."""
import collections
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent))
from labels import CROPS, IMAGENET_MEAN, IMAGENET_STD, load_label_maps, save_label_maps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def build_transforms(img_size: int = 256) -> Tuple[transforms.Compose, transforms.Compose]:
    """Create training and evaluation torchvision transform pipelines."""
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.15)),
    ])
    eval_resize = int(round(img_size * 1.14))
    eval_tf = transforms.Compose([
        transforms.Resize(eval_resize),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def discover_label_maps(split_root: Path, crops: Sequence[str] = CROPS) -> Dict:
    """Scan train split folders to produce deterministic crop and per-crop class mappings."""
    crop_to_idx = {c: i for i, c in enumerate(crops)}
    cond_to_idx: Dict[str, Dict[str, int]] = {}
    idx_to_cond: Dict[str, List[str]] = {}
    for crop in crops:
        train_dir = split_root / crop / "train"
        if not train_dir.exists():
            raise FileNotFoundError(f"Missing split directory: {train_dir}")
        classes = sorted(d.name for d in train_dir.iterdir() if d.is_dir())
        if not classes:
            raise RuntimeError(f"No class folders found in {train_dir}")
        cond_to_idx[crop] = {cls_name: i for i, cls_name in enumerate(classes)}
        idx_to_cond[crop] = classes
    return {
        "crops": list(crops),
        "crop_to_idx": crop_to_idx,
        "cond_to_idx": cond_to_idx,
        "idx_to_cond": idx_to_cond,
    }


class PlantMultiHeadDataset(Dataset):
    """Multi-crop plant disease & pest dataset yielding (image_tensor, crop_idx, cond_idx)."""

    def __init__(
        self,
        split_root: Path,
        split: str,
        label_maps: Dict,
        transform: Optional[transforms.Compose] = None,
        max_per_class: int = 0,
        seed: int = 42,
    ):
        self.split_root = Path(split_root)
        self.split = split
        self.label_maps = label_maps
        self.transform = transform
        self.samples: List[Tuple[str, int, int]] = []
        self.class_counts: Dict[Tuple[int, int], int] = collections.Counter()
        self.crop_counts: Dict[int, int] = collections.Counter()

        rng = random.Random(seed)
        crop_to_idx = label_maps["crop_to_idx"]
        cond_to_idx = label_maps["cond_to_idx"]

        for crop in label_maps["crops"]:
            c_idx = crop_to_idx[crop]
            sdir = self.split_root / crop / split
            if not sdir.exists():
                continue
            for cls_name, k_idx in cond_to_idx[crop].items():
                cls_dir = sdir / cls_name
                if not cls_dir.exists():
                    continue
                files = sorted(
                    str(p) for p in cls_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS
                )
                if max_per_class > 0 and len(files) > max_per_class:
                    rng.shuffle(files)
                    files = files[:max_per_class]
                for fpath in files:
                    self.samples.append((fpath, c_idx, k_idx))
                    self.class_counts[(c_idx, k_idx)] += 1
                    self.crop_counts[c_idx] += 1

        if not self.samples:
            raise RuntimeError(f"No images found in {self.split_root} for split='{split}'")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        fpath, c_idx, k_idx = self.samples[idx]
        with Image.open(fpath) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if self.transform is not None:
                tensor = self.transform(im)
            else:
                tensor = transforms.ToTensor()(im)
        return tensor, c_idx, k_idx


def build_weighted_sampler(
    dataset: PlantMultiHeadDataset,
    alpha: float = 0.5,
    num_samples: Optional[int] = None,
) -> WeightedRandomSampler:
    """Create a smoothed inverse-frequency WeightedRandomSampler across all (crop, class) pairs."""
    weights = []
    for _, c_idx, k_idx in dataset.samples:
        cnt = max(1, dataset.class_counts[(c_idx, k_idx)])
        weights.append(1.0 / (cnt ** alpha))
    weight_tensor = torch.as_tensor(weights, dtype=torch.double)
    target_n = num_samples if num_samples and num_samples > 0 else len(dataset)
    return WeightedRandomSampler(weights=weight_tensor, num_samples=target_n, replacement=True)


def build_loss_weights(
    dataset: PlantMultiHeadDataset,
    label_maps: Dict,
    alpha: float = 0.25,
    max_weight: float = 5.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute mild smoothed per-crop and per-condition loss weights."""
    crops = label_maps["crops"]
    crop_cnts = [max(1, dataset.crop_counts[label_maps["crop_to_idx"][c]]) for c in crops]
    max_crop = max(crop_cnts)
    crop_w = torch.tensor(
        [min(max_weight, (max_crop / c) ** alpha) for c in crop_cnts],
        dtype=torch.float32,
    )

    cond_weights: Dict[str, torch.Tensor] = {}
    for crop in crops:
        c_idx = label_maps["crop_to_idx"][crop]
        classes = label_maps["idx_to_cond"][crop]
        cnts = [max(1, dataset.class_counts[(c_idx, k)]) for k in range(len(classes))]
        max_k = max(cnts)
        cond_weights[crop] = torch.tensor(
            [min(max_weight, (max_k / cnt) ** alpha) for cnt in cnts],
            dtype=torch.float32,
        )
    return crop_w, cond_weights
