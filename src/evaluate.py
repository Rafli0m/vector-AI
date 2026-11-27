"""Evaluation utilities and standalone CLI for evaluating a trained Multi-Head ConvNeXt checkpoint."""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from dataset import PlantMultiHeadDataset, build_transforms
from model import ConvNeXtMultiHeadClassifier


def compute_multihead_loss(
    crop_logits: torch.Tensor,
    cond_logits: Dict[str, torch.Tensor],
    crop_targets: torch.Tensor,
    cond_targets: torch.Tensor,
    label_maps: Dict,
    crop_weights: Optional[torch.Tensor] = None,
    cond_weights: Optional[Dict[str, torch.Tensor]] = None,
    crop_loss_alpha: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute weighted crop + per-crop masked condition cross-entropy loss."""
    crop_loss = F.cross_entropy(
        crop_logits, crop_targets, weight=crop_weights, label_smoothing=0.05
    )
    cond_loss_sum = crop_logits.new_zeros(())
    batch_n = crop_targets.size(0)
    for crop in label_maps["crops"]:
        c_idx = label_maps["crop_to_idx"][crop]
        mask = crop_targets == c_idx
        if mask.any():
            w = cond_weights[crop] if cond_weights else None
            c_loss = F.cross_entropy(
                cond_logits[crop][mask],
                cond_targets[mask],
                weight=w,
                label_smoothing=0.1,
            )
            cond_loss_sum = cond_loss_sum + c_loss * mask.sum()
    cond_loss = cond_loss_sum / max(1, batch_n)
    total_loss = crop_loss_alpha * crop_loss + cond_loss
    return total_loss, crop_loss, cond_loss


@torch.no_grad()
def evaluate_loader(
    model: ConvNeXtMultiHeadClassifier,
    loader: DataLoader,
    device: torch.device,
    label_maps: Dict,
    use_amp: bool = False,
    use_channels_last: bool = False,
) -> Dict:
    """Evaluate crop accuracy, joint accuracy, and per-crop Macro F1 scores."""
    model.eval()
    crops = label_maps["crops"]
    crop_to_idx = label_maps["crop_to_idx"]

    all_crop_true: List[int] = []
    all_crop_pred: List[int] = []
    joint_correct = 0
    total_samples = 0
    total_loss = 0.0

    per_crop_true: Dict[str, List[int]] = {c: [] for c in crops}
    per_crop_pred: Dict[str, List[int]] = {c: [] for c in crops}

    for images, crop_t, cond_t in loader:
        if use_channels_last:
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        else:
            images = images.to(device, non_blocking=True)
        crop_t = crop_t.to(device, non_blocking=True)
        cond_t = cond_t.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            crop_logits, cond_logits = model(images)
            loss, _, _ = compute_multihead_loss(
                crop_logits, cond_logits, crop_t, cond_t, label_maps
            )

        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        pred_crops = crop_logits.argmax(dim=1)
        all_crop_true.extend(crop_t.cpu().tolist())
        all_crop_pred.extend(pred_crops.cpu().tolist())

        # Per-sample condition prediction using predicted crop head (end-to-end joint accuracy)
        pred_cond_e2e = torch.empty_like(cond_t)
        for crop in crops:
            c_idx = crop_to_idx[crop]
            pred_mask = pred_crops == c_idx
            if pred_mask.any():
                pred_cond_e2e[pred_mask] = cond_logits[crop][pred_mask].argmax(dim=1)

            # Oracle-crop condition accuracy & F1 on true crop samples
            true_mask = crop_t == c_idx
            if true_mask.any():
                per_crop_true[crop].extend(cond_t[true_mask].cpu().tolist())
                per_crop_pred[crop].extend(cond_logits[crop][true_mask].argmax(dim=1).cpu().tolist())

        joint_correct += int(((pred_crops == crop_t) & (pred_cond_e2e == cond_t)).sum().item())

    crop_acc = float(accuracy_score(all_crop_true, all_crop_pred)) if total_samples else 0.0
    joint_acc = joint_correct / max(1, total_samples)

    per_crop_metrics = {}
    macro_f1_values = []
    for crop in crops:
        yt = per_crop_true[crop]
        yp = per_crop_pred[crop]
        if not yt:
            continue
        c_acc = float(accuracy_score(yt, yp))
        c_macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        c_weighted_f1 = float(f1_score(yt, yp, average="weighted", zero_division=0))
        macro_f1_values.append(c_macro_f1)

        # Per-class F1 breakdown
        classes = label_maps["idx_to_cond"][crop]
        labels_idx = list(range(len(classes)))
        class_f1s = f1_score(yt, yp, labels=labels_idx, average=None, zero_division=0)
        per_class = {
            classes[i]: round(float(class_f1s[i]), 4)
            for i in labels_idx
        }
        lowest_classes = sorted(per_class.items(), key=lambda x: x[1])[:5]
        per_crop_metrics[crop] = {
            "samples": len(yt),
            "acc": round(c_acc, 4),
            "macro_f1": round(c_macro_f1, 4),
            "weighted_f1": round(c_weighted_f1, 4),
            "lowest_5_f1": lowest_classes,
            "per_class_f1": per_class,
        }

    mean_macro_f1 = sum(macro_f1_values) / max(1, len(macro_f1_values))
    return {
        "loss": round(total_loss / max(1, total_samples), 4),
        "samples": total_samples,
        "crop_acc": round(crop_acc, 4),
        "joint_acc": round(joint_acc, 4),
        "mean_macro_f1": round(mean_macro_f1, 4),
        "per_crop": per_crop_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate ConvNeXt Multi-Head model on val/test split.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_model.pt"))
    parser.add_argument("--split-root", type=Path, default=Path("dataset_split"))
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-per-class", type=int, default=0)
    parser.add_argument("--out-json", type=Path, default=Path("checkpoints/test_evaluation.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    label_maps = ckpt["label_maps"]
    img_size = ckpt.get("img_size", 256)
    arch = ckpt.get("arch", "tiny")

    _, eval_tf = build_transforms(img_size)
    ds = PlantMultiHeadDataset(
        args.split_root, args.split, label_maps, transform=eval_tf, max_per_class=args.max_per_class
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    crop_counts = {c: len(label_maps["idx_to_cond"][c]) for c in label_maps["crops"]}
    model = ConvNeXtMultiHeadClassifier(crop_counts, arch=arch, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    metrics = evaluate_loader(model, loader, device, label_maps, use_amp=torch.cuda.is_available())
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"=== Evaluation ({args.split}) on {metrics['samples']:,} images ===")
    print(f"Loss: {metrics['loss']:.4f} | Crop Acc: {metrics['crop_acc']:.4f} | Joint Acc: {metrics['joint_acc']:.4f} | Mean Macro F1: {metrics['mean_macro_f1']:.4f}")
    for crop, cm in metrics["per_crop"].items():
        print(f"  [{crop.upper()}] n={cm['samples']:,} | Acc={cm['acc']:.4f} | MacroF1={cm['macro_f1']:.4f} | Lowest5={cm['lowest_5_f1']}")


if __name__ == "__main__":
    main()
