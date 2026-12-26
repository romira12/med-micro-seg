from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import discover_pairs, inspect_pairs, split_pairs, write_manifest
from .evaluation import evaluate
from .training import train_model
from .medsam_finetune import train_medsam


def main() -> None:
    parser = argparse.ArgumentParser(prog="smallmedseg", description="Small medical image segmentation workflow")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Pair image/mask files and create a case-level split manifest")
    prepare.add_argument("--dataset", required=True)
    prepare.add_argument("--images", type=Path, required=True)
    prepare.add_argument("--masks", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=42)

    train = commands.add_parser("train", help="Train U-Net, Swin-Unet, or lightweight TransUNet")
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--model", choices=["unet", "swin_unet", "transunet"], required=True)
    train.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument("--image-size", type=int, default=256)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--patience", type=int, default=14)
    train.add_argument("--pretrained", action="store_true", help="Initialize from ImageNet-1K pretrained backbone where supported")
    train.add_argument("--tiled", action="store_true", help="Use native-resolution patch training and stitched inference")
    train.add_argument("--stride", type=int, default=192)
    train.add_argument("--patches-per-image", type=int, default=16)

    train_medsam_cmd = commands.add_parser("train-medsam", help="Fine-tune MedSAM's mask decoder with image-only automatic prompts")
    train_medsam_cmd.add_argument("--manifest", type=Path, required=True)
    train_medsam_cmd.add_argument("--dataset", choices=["monuseg", "drive", "busi"], required=True)
    train_medsam_cmd.add_argument("--full-image", action="store_true", help="Use full-frame [0,0,W,H] automatic prompt instead of sub-tiles")
    train_medsam_cmd.add_argument("--base-checkpoint", type=Path, default=Path("checkpoints/medsam_vit_b.pth"))
    train_medsam_cmd.add_argument("--checkpoint", type=Path, required=True)
    train_medsam_cmd.add_argument("--tile-size", type=int, default=256)
    train_medsam_cmd.add_argument("--stride", type=int, default=192)
    train_medsam_cmd.add_argument("--epochs", type=int, default=30)
    train_medsam_cmd.add_argument("--learning-rate", type=float, default=1e-4)
    train_medsam_cmd.add_argument("--channelwise-resize", action="store_true", help="Use independent cubic RGB interpolation with global clipping")
    train_medsam_cmd.add_argument("--encoder-amp", action="store_true", help="Use FP16 autocast for frozen CUDA image encoder")
    train_medsam_cmd.add_argument("--seed", type=int, default=42)
    train_medsam_cmd.add_argument("--patience", type=int, default=7)

    evaluate_cmd = commands.add_parser("evaluate", help="Evaluate a model on the held-out test split")
    evaluate_cmd.add_argument("--manifest", type=Path, required=True)
    evaluate_cmd.add_argument("--model", choices=["otsu", "otsu_enhanced", "unet", "swin_unet", "transunet", "medsam", "medsam_tiled"], required=True)
    evaluate_cmd.add_argument("--dataset", choices=["monuseg", "drive", "busi"])
    evaluate_cmd.add_argument("--otsu-config", type=Path)
    evaluate_cmd.add_argument("--output-dir", type=Path, required=True)
    evaluate_cmd.add_argument("--checkpoint", type=Path)
    evaluate_cmd.add_argument("--sam-checkpoint", type=Path)
    evaluate_cmd.add_argument("--image-size", type=int)
    evaluate_cmd.add_argument("--prompt-protocol", choices=["oracle-box"])

    args = parser.parse_args()
    if args.command == "prepare":
        pairs = discover_pairs(args.images, args.masks)
        warnings = inspect_pairs(pairs)
        rows = split_pairs(pairs, seed=args.seed)
        write_manifest(rows, args.output)
        counts = {split: sum(row["split"] == split for row in rows) for split in ("train", "val", "test")}
        print(json.dumps({"dataset": args.dataset, "manifest": str(args.output), "records": len(rows), "counts": counts, "annotation_warnings": warnings}, ensure_ascii=False, indent=2))
    elif args.command == "train":
        result = train_model(
            args.manifest, args.model, args.checkpoint, args.image_size,
            args.epochs, args.batch_size, args.learning_rate, args.seed, args.patience,
            pretrained=args.pretrained, tiled=args.tiled, stride=args.stride,
            patches_per_image=args.patches_per_image,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "train-medsam":
        result = train_medsam(
            args.manifest, args.base_checkpoint, args.checkpoint, args.dataset,
            tile_size=args.tile_size, stride=args.stride, epochs=args.epochs,
            learning_rate=args.learning_rate, seed=args.seed, patience=args.patience,
            encoder_amp=args.encoder_amp, channelwise_resize=args.channelwise_resize,
            full_image=args.full_image,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "evaluate":
        result = evaluate(args.manifest, args.model, args.output_dir, args.checkpoint, args.image_size, args.sam_checkpoint, args.prompt_protocol, args.dataset, args.otsu_config)
        print(json.dumps(result, ensure_ascii=False, indent=2))
