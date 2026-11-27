"""Inference module & CLI supporting both PyTorch (.pt) and ONNX (.onnx) Multi-Head models."""
import argparse
import io
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from labels import IMAGENET_MEAN, IMAGENET_STD, load_label_maps, parse_condition_category

_BILINEAR = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR


def _softmax_np(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def _preprocess_pil_to_numpy(img: Image.Image, img_size: int) -> np.ndarray:
    """Resize, center-crop, and ImageNet-normalize a PIL image to NCHW float32 array."""
    eval_resize = int(round(img_size * 1.14))
    w, h = img.size
    if w < h:
        new_w = eval_resize
        new_h = int(eval_resize * h / w)
    else:
        new_h = eval_resize
        new_w = int(eval_resize * w / h)
    resized = img.resize((new_w, new_h), _BILINEAR)
    left = int(round((new_w - img_size) / 2.0))
    top = int(round((new_h - img_size) / 2.0))
    cropped = resized.crop((left, top, left + img_size, top + img_size))

    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...], dtype=np.float32)


class PlantDiseasePredictor:
    """Unified predictor for ConvNeXt Multi-Head (.onnx via ONNXRuntime, or .pt via PyTorch)."""

    def __init__(
        self,
        model_path: Path,
        label_maps_path: Optional[Path] = None,
        img_size: Optional[int] = None,
        device: Optional[str] = None,
    ):
        self.model_path = Path(model_path)
        self.is_onnx = self.model_path.suffix.lower() == ".onnx"
        self._torch = None

        if self.is_onnx:
            import onnxruntime as ort

            lm_path = label_maps_path or (self.model_path.parent / "label_maps.json")
            if not lm_path.exists():
                raise FileNotFoundError(f"ONNX inference requires label_maps.json at {lm_path}")
            self.label_maps = load_label_maps(lm_path)
            self.img_size = img_size or int(self.label_maps.get("img_size", 256))
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if ort.get_device() == "GPU" else ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(self.model_path), providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.model = None
            self.device = None
        else:
            import torch
            from model import ConvNeXtMultiHeadClassifier

            self._torch = torch
            dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            self.device = dev
            ckpt = torch.load(self.model_path, map_location=dev, weights_only=False)
            self.label_maps = ckpt["label_maps"]
            self.img_size = img_size or int(ckpt.get("img_size", 256))
            arch = ckpt.get("arch", "tiny")
            crop_counts = {c: len(self.label_maps["idx_to_cond"][c]) for c in self.label_maps["crops"]}
            self.model = ConvNeXtMultiHeadClassifier(crop_counts, arch=arch, pretrained=False).to(dev)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
            self.session = None

    def _run_raw(self, batch: np.ndarray) -> List[np.ndarray]:
        if self.is_onnx:
            outs = self.session.run(None, {self.input_name: batch})
            return [np.asarray(o[0], dtype=np.float32) for o in outs]
        with self._torch.no_grad():
            tensor = self._torch.from_numpy(batch).to(self.device)
            crop_l, cond_dict = self.model(tensor)
            return [
                crop_l[0].cpu().numpy(),
                cond_dict["chili"][0].cpu().numpy(),
                cond_dict["corn"][0].cpu().numpy(),
                cond_dict["rice"][0].cpu().numpy(),
            ]

    def predict_pil(self, img: Image.Image, top_k: int = 3) -> Dict:
        img = ImageOps.exif_transpose(img).convert("RGB")
        batch = _preprocess_pil_to_numpy(img, self.img_size)
        crop_logits, chili_logits, corn_logits, rice_logits = self._run_raw(batch)

        crops = self.label_maps["crops"]
        crop_probs = _softmax_np(crop_logits)
        best_crop_idx = int(np.argmax(crop_probs))
        best_crop = crops[best_crop_idx]

        cond_logits_by_crop = {"chili": chili_logits, "corn": corn_logits, "rice": rice_logits}
        cond_probs_by_crop = {c: _softmax_np(cond_logits_by_crop[c]) for c in crops}

        best_cond_probs = cond_probs_by_crop[best_crop]
        best_cond_idx = int(np.argmax(best_cond_probs))
        best_cond_name = self.label_maps["idx_to_cond"][best_crop][best_cond_idx]

        top_idxs = np.argsort(-best_cond_probs)[:top_k]
        top_conditions = [
            {
                "label": self.label_maps["idx_to_cond"][best_crop][int(i)],
                "category": parse_condition_category(self.label_maps["idx_to_cond"][best_crop][int(i)]),
                "confidence": round(float(best_cond_probs[int(i)]), 4),
            }
            for i in top_idxs
        ]

        # Global joint probabilities P(crop) * P(cond | crop)
        global_candidates = []
        for c_i, c_name in enumerate(crops):
            p_crop = float(crop_probs[c_i])
            c_probs = cond_probs_by_crop[c_name]
            names = self.label_maps["idx_to_cond"][c_name]
            for k_i, k_name in enumerate(names):
                global_candidates.append({
                    "crop": c_name,
                    "label": k_name,
                    "category": parse_condition_category(k_name),
                    "joint_confidence": round(p_crop * float(c_probs[k_i]), 4),
                })
        global_candidates.sort(key=lambda x: x["joint_confidence"], reverse=True)

        return {
            "crop": {
                "label": best_crop,
                "confidence": round(float(crop_probs[best_crop_idx]), 4),
                "probabilities": {crops[i]: round(float(crop_probs[i]), 4) for i in range(len(crops))},
            },
            "condition": {
                "label": best_cond_name,
                "category": parse_condition_category(best_cond_name),
                "confidence": round(float(best_cond_probs[best_cond_idx]), 4),
            },
            "top_conditions": top_conditions,
            "top_global": global_candidates[:top_k],
        }

    def predict_bytes(self, data: bytes, top_k: int = 3) -> Dict:
        with Image.open(io.BytesIO(data)) as im:
            return self.predict_pil(im, top_k=top_k)

    def predict_file(self, path: Path, top_k: int = 3) -> Dict:
        with Image.open(path) as im:
            return self.predict_pil(im, top_k=top_k)


def main():
    parser = argparse.ArgumentParser(description="Predict crop and disease/pest from an image.")
    parser.add_argument("image", type=Path, help="Path to input image")
    parser.add_argument("--model", type=Path, default=Path("checkpoints/best_model.pt"))
    parser.add_argument("--label-maps", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    predictor = PlantDiseasePredictor(args.model, label_maps_path=args.label_maps)
    result = predictor.predict_file(args.image, top_k=args.top_k)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
