"""Build normalized ConvNeXt backbone feature centroids from train split for OOD detection."""
import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from labels import load_label_maps
from predict import _preprocess_pil_to_numpy

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def extract_features_batched(
    sess: ort.InferenceSession,
    input_name: str,
    paths: List[Path],
    img_size: int,
    batch_size: int = 32,
) -> np.ndarray:
    chunks = []
    for i in range(0, len(paths), batch_size):
        batch_paths = paths[i : i + batch_size]
        arrs = []
        for p in batch_paths:
            with Image.open(p) as raw:
                im = ImageOps.exif_transpose(raw).convert("RGB")
                arrs.append(_preprocess_pil_to_numpy(im, img_size)[0])
        batch = np.stack(arrs, axis=0)
        outs = sess.run(["features"], {input_name: batch})
        feats = np.asarray(outs[0], dtype=np.float32)
        norms = np.clip(np.linalg.norm(feats, axis=1, keepdims=True), 1e-8, None)
        chunks.append(feats / norms)
    return np.concatenate(chunks, axis=0)


def two_cluster_centroids(unit_feats: np.ndarray) -> List[np.ndarray]:
    """Compute primary centroid plus optional 2nd sub-centroid if bimodal variance is present."""
    mean_c = unit_feats.mean(axis=0)
    mean_c = mean_c / max(1e-8, float(np.linalg.norm(mean_c)))
    if len(unit_feats) < 8:
        return [mean_c]
    # Simple 2-step deterministic farthest-pair initialization k-means on unit sphere
    sims = unit_feats @ mean_c
    seed_a = unit_feats[int(np.argmin(sims))]
    seed_b = unit_feats[int(np.argmax(unit_feats @ (-seed_a)))]
    c1, c2 = seed_a.copy(), seed_b.copy()
    for _ in range(5):
        assign_1 = (unit_feats @ c1) >= (unit_feats @ c2)
        if assign_1.sum() >= 3 and (~assign_1).sum() >= 3:
            c1 = unit_feats[assign_1].mean(axis=0)
            c1 /= max(1e-8, float(np.linalg.norm(c1)))
            c2 = unit_feats[~assign_1].mean(axis=0)
            c2 /= max(1e-8, float(np.linalg.norm(c2)))
        else:
            return [mean_c]
    # Keep distinct sub-centroids only when meaningfully separated
    if float(c1 @ c2) < 0.85:
        return [c1, c2]
    return [mean_c]


def main():
    parser = argparse.ArgumentParser(description="Build class feature centroids for OOD rejection.")
    parser.add_argument("--split-root", type=Path, default=Path("dataset_split"))
    parser.add_argument("--onnx-model", type=Path, default=Path("checkpoints/plant_convnext_multihead.onnx"))
    parser.add_argument("--label-maps", type=Path, default=Path("checkpoints/label_maps.json"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/feature_centroids.npz"))
    parser.add_argument("--samples-per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    label_maps = load_label_maps(args.label_maps)
    img_size = int(label_maps.get("img_size", 256))
    sess = ort.InferenceSession(str(args.onnx_model), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    rng = np.random.RandomState(args.seed)

    single_centroids = []
    multi_centroids = []
    labels = []

    for crop in label_maps["crops"]:
        for cls_name in label_maps["idx_to_cond"][crop]:
            cls_dir = args.split_root / crop / "train" / cls_name
            files = sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
            if len(files) > args.samples_per_class:
                idxs = sorted(rng.choice(len(files), size=args.samples_per_class, replace=False))
                files = [files[i] for i in idxs]
            unit_feats = extract_features_batched(sess, inp_name, files, img_size)
            c_mean = unit_feats.mean(axis=0)
            c_mean /= max(1e-8, float(np.linalg.norm(c_mean)))
            single_centroids.append(c_mean)
            for sub_c in two_cluster_centroids(unit_feats):
                multi_centroids.append(sub_c)
                labels.append(f"{crop}/{cls_name}")

    single_arr = np.stack(single_centroids, axis=0).astype(np.float16)
    multi_arr = np.stack(multi_centroids, axis=0).astype(np.float16)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        single_centroids=single_arr,
        centroids=multi_arr,
        labels=np.array(labels),
    )
    print(
        f"Saved {args.out} ({args.out.stat().st_size / 1024:.1f} KB) | "
        f"single={single_arr.shape}, multi={multi_arr.shape}"
    )


if __name__ == "__main__":
    main()
