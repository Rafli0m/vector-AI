"""Training script for ConvNeXt Multi-Head plant crop + disease/pest classifier."""
import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from dataset import (
    PlantMultiHeadDataset,
    build_loss_weights,
    build_transforms,
    build_weighted_sampler,
    discover_label_maps,
    save_label_maps,
)
from evaluate import compute_multihead_loss, evaluate_loader
from model import ConvNeXtMultiHeadClassifier


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_backbone_grad(model: ConvNeXtMultiHeadClassifier, requires_grad: bool):
    for p in model.features.parameters():
        p.requires_grad = requires_grad


def build_optimizer(model: ConvNeXtMultiHeadClassifier, lr: float, weight_decay: float, backbone_lr_mult: float = 0.2):
    backbone_params = [p for p in model.features.parameters() if p.requires_grad]
    head_params = (
        list(model.norm_flatten.parameters())
        + list(model.crop_head.parameters())
        + list(model.condition_heads.parameters())
    )
    param_groups = [{"params": head_params, "lr": lr}]
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr * backbone_lr_mult})
    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


def train_one_epoch(
    model: ConvNeXtMultiHeadClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    label_maps: Dict,
    crop_w: torch.Tensor,
    cond_w: Dict[str, torch.Tensor],
    crop_loss_alpha: float,
    use_amp: bool,
    use_channels_last: bool = False,
    log_interval: int = 100,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_crop_loss = 0.0
    total_cond_loss = 0.0
    total_n = 0
    t0 = time.time()

    for step, (images, crop_t, cond_t) in enumerate(loader, start=1):
        if use_channels_last:
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        else:
            images = images.to(device, non_blocking=True)
        crop_t = crop_t.to(device, non_blocking=True)
        cond_t = cond_t.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            crop_logits, cond_logits = model(images)
            loss, c_loss, d_loss = compute_multihead_loss(
                crop_logits,
                cond_logits,
                crop_t,
                cond_t,
                label_maps,
                crop_weights=crop_w,
                cond_weights=cond_w,
                crop_loss_alpha=crop_loss_alpha,
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        total_crop_loss += float(c_loss.item()) * bs
        total_cond_loss += float(d_loss.item()) * bs
        total_n += bs

        if log_interval > 0 and (step % log_interval == 0 or step == len(loader)):
            elapsed = time.time() - t0
            print(
                f"    step {step}/{len(loader)} | loss={total_loss/total_n:.4f} "
                f"(crop={total_crop_loss/total_n:.4f}, cond={total_cond_loss/total_n:.4f}) "
                f"| {elapsed:.1f}s",
                flush=True,
            )

    return {
        "train_loss": round(total_loss / max(1, total_n), 4),
        "train_crop_loss": round(total_crop_loss / max(1, total_n), 4),
        "train_cond_loss": round(total_cond_loss / max(1, total_n), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Train ConvNeXt Multi-Head Plant Crop + Disease/Pest Classifier")
    parser.add_argument("--split-root", type=Path, default=Path("dataset_split"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--arch", type=str, default="tiny", choices=["tiny", "small"])
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--freeze-epochs", type=int, default=1, help="Warmup epochs with frozen ConvNeXt features")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--sampler-alpha", type=float, default=0.5, help="Inverse-frequency exponent for sampler (0=off, 0.5=sqrt)")
    parser.add_argument("--loss-weight-alpha", type=float, default=0.25, help="Mild exponent for CE class weights")
    parser.add_argument("--epoch-samples", type=int, default=0, help="Samples drawn per epoch via WeightedRandomSampler (0=full train size)")
    parser.add_argument("--crop-loss-alpha", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=-1, help="-1=auto (0 on Windows CPU, 4 on CUDA/Linux)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience after freeze-epochs (0=disabled)")
    parser.add_argument("--no-channels-last", action="store_true", help="Disable channels_last layout optimization on CUDA")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Fast 1-epoch verification using tiny stratified subset")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    use_channels_last = (device.type == "cuda") and (not args.no_channels_last)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    if args.num_workers < 0:
        num_workers = 0 if (os.name == "nt" and not use_amp) else 4
    else:
        num_workers = args.num_workers

    if args.smoke_test:
        args.epochs = 1
        args.freeze_epochs = 0
        args.img_size = 128
        args.batch_size = 16
        max_train_per_cls = 2
        max_val_per_cls = 1
        args.epoch_samples = 96
        log_interval = 3
    else:
        max_train_per_cls = 0
        max_val_per_cls = 0
        log_interval = 100

    args.out_dir.mkdir(parents=True, exist_ok=True)
    label_maps = discover_label_maps(args.split_root)
    save_label_maps(label_maps, args.out_dir / "label_maps.json")

    train_tf, eval_tf = build_transforms(args.img_size)
    train_ds = PlantMultiHeadDataset(
        args.split_root, "train", label_maps, transform=train_tf, max_per_class=max_train_per_cls, seed=args.seed
    )
    val_ds = PlantMultiHeadDataset(
        args.split_root, "val", label_maps, transform=eval_tf, max_per_class=max_val_per_cls, seed=args.seed
    )

    sampler = build_weighted_sampler(train_ds, alpha=args.sampler_alpha, num_samples=args.epoch_samples)
    dl_extra = {"persistent_workers": True, "prefetch_factor": 2} if num_workers > 0 else {}
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=use_amp,
        drop_last=False,
        **dl_extra,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_amp,
        **dl_extra,
    )

    crop_w, cond_w = build_loss_weights(train_ds, label_maps, alpha=args.loss_weight_alpha)
    crop_w = crop_w.to(device)
    cond_w = {k: v.to(device) for k, v in cond_w.items()}

    crop_class_counts = {c: len(label_maps["idx_to_cond"][c]) for c in label_maps["crops"]}
    model = ConvNeXtMultiHeadClassifier(
        crop_class_counts=crop_class_counts,
        arch=args.arch,
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
    ).to(device)
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)

    start_epoch = 1
    best_score = -1.0
    epochs_no_improve = 0
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if args.freeze_epochs > 0:
        set_backbone_grad(model, False)
    optimizer = build_optimizer(model, args.lr, args.weight_decay, args.backbone_lr_mult)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)

    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if use_channels_last:
            model = model.to(memory_format=torch.channels_last)
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        if start_epoch > args.freeze_epochs:
            set_backbone_grad(model, True)
            optimizer = build_optimizer(model, args.lr, args.weight_decay, args.backbone_lr_mult)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs - args.freeze_epochs), eta_min=1e-6
            )
        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception:
                pass
        if "scheduler_state_dict" in ckpt:
            try:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except Exception:
                pass
        if "scaler_state_dict" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        print(f"Resumed from {args.resume} at epoch {start_epoch} (best_score={best_score:.4f})", flush=True)

    history_path = args.out_dir / "training_history.csv"
    write_header = not history_path.exists() or start_epoch == 1
    if write_header:
        with open(history_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "epoch", "train_loss", "val_loss", "val_crop_acc", "val_joint_acc",
                "val_mean_macro_f1", "rice_f1", "corn_f1", "chili_f1",
            ])

    print(
        f"Training ConvNeXt-{args.arch} Multi-Head on {device} (AMP={use_amp}, channels_last={use_channels_last}, "
        f"workers={num_workers}, patience={args.patience}) | "
        f"train={len(train_ds):,} (epoch_draw={len(sampler):,}), val={len(val_ds):,}, "
        f"classes={crop_class_counts}",
        flush=True,
    )

    for epoch in range(start_epoch, args.epochs + 1):
        if args.freeze_epochs > 0 and epoch == args.freeze_epochs + 1:
            print(f"\n[Epoch {epoch}] Unfreezing ConvNeXt backbone for full fine-tuning...", flush=True)
            set_backbone_grad(model, True)
            optimizer = build_optimizer(model, args.lr, args.weight_decay, args.backbone_lr_mult)
            rem = max(1, args.epochs - args.freeze_epochs)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=rem, eta_min=1e-6)
            epochs_no_improve = 0

        print(f"\n=== Epoch {epoch}/{args.epochs} ===", flush=True)
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scaler, device, label_maps,
            crop_w, cond_w, args.crop_loss_alpha, use_amp,
            use_channels_last=use_channels_last, log_interval=log_interval,
        )
        scheduler.step()

        val_metrics = evaluate_loader(
            model, val_loader, device, label_maps,
            use_amp=use_amp, use_channels_last=use_channels_last,
        )
        pc = val_metrics["per_crop"]
        rice_f1 = pc.get("rice", {}).get("macro_f1", 0.0)
        corn_f1 = pc.get("corn", {}).get("macro_f1", 0.0)
        chili_f1 = pc.get("chili", {}).get("macro_f1", 0.0)

        print(
            f"  [VAL] loss={val_metrics['loss']:.4f} | crop_acc={val_metrics['crop_acc']:.4f} | "
            f"joint_acc={val_metrics['joint_acc']:.4f} | mean_macro_f1={val_metrics['mean_macro_f1']:.4f} "
            f"(rice={rice_f1:.4f}, corn={corn_f1:.4f}, chili={chili_f1:.4f})",
            flush=True,
        )

        with open(history_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, train_metrics["train_loss"], val_metrics["loss"],
                val_metrics["crop_acc"], val_metrics["joint_acc"],
                val_metrics["mean_macro_f1"], rice_f1, corn_f1, chili_f1,
            ])

        score = val_metrics["mean_macro_f1"]
        improved = score > best_score
        if improved:
            best_score = score
            epochs_no_improve = 0
        elif epoch > args.freeze_epochs:
            epochs_no_improve += 1

        # Save contiguous CPU weights for cross-platform CPU/ONNX compatibility
        clean_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        ckpt_payload = {
            "epoch": epoch,
            "best_score": best_score,
            "epochs_no_improve": epochs_no_improve,
            "arch": args.arch,
            "img_size": args.img_size,
            "dropout": args.dropout,
            "label_maps": label_maps,
            "model_state_dict": clean_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "val_metrics": val_metrics,
        }
        torch.save(ckpt_payload, args.out_dir / "last_model.pt")
        if improved:
            torch.save(ckpt_payload, args.out_dir / "best_model.pt")
            print(f"  [SAVED] New best_model.pt (mean_macro_f1={best_score:.4f})", flush=True)
        elif args.patience > 0 and epoch > args.freeze_epochs and epochs_no_improve >= args.patience:
            print(f"  [EARLY STOP] No val improvement for {epochs_no_improve} epochs. Stopping early.", flush=True)
            break


if __name__ == "__main__":
    main()
