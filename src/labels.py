"""Zero-dependency label map and normalization constants shared across training and lightweight ONNX inference."""
import json
from pathlib import Path
from typing import Dict, Tuple

CROPS: Tuple[str, ...] = ("chili", "corn", "rice")
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def save_label_maps(label_maps: Dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(label_maps, indent=2), encoding="utf-8")


def load_label_maps(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_condition_category(cond_name: str) -> str:
    if cond_name == "healthy":
        return "healthy"
    for prefix in ("pest", "disease", "deficiency", "stress"):
        if cond_name.startswith(f"{prefix}_"):
            return prefix
    return "other"
