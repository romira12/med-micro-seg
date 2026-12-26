from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import read_manifest, to_project_relative
from .inference import (
    load_torch_model,
    medsam_probability,
    otsu_probability,
    target_box,
    torch_probability,
)
from .medsam_finetune import medsam_tiled_probability
from .metrics import binary_metrics
from .otsu_enhanced import SIZE, enhanced_otsu, load_config

METRIC_NAMES = ("dice", "iou", "precision", "recall", "hd95")


def _summarize_subset(rows: list[dict[str, object]]) -> dict[str, object]:
    if not rows:
        return {"cases": 0}
    out: dict[str, object] = {"cases": len(rows)}
    for name in METRIC_NAMES:
        vals = [float(r[name]) for r in rows if np.isfinite(float(r[name]))]
        out[name] = float(np.mean(vals)) if vals else float("nan")
    out["hd95_valid_cases"] = int(sum(np.isfinite(float(r["hd95"])) for r in rows))
    empty_gt = [r for r in rows if float(r.get("fg_fraction", 0.0)) == 0.0]
    if empty_gt:
        out["zero_fp_rate"] = float(np.mean([1.0 if int(r.get("pred_pixels", 0)) == 0 else 0.0 for r in empty_gt]))
    return out


def evaluate(
    manifest: Path,
    model_name: str,
    output_dir: Path,
    checkpoint: Path | None = None,
    image_size: int | None = None,
    sam_checkpoint: Path | None = None,
    prompt_protocol: str | None = None,
    dataset: str | None = None,
    otsu_config: Path | None = None,
) -> dict[str, object]:
    started = time.perf_counter()
    rows = read_manifest(manifest, "test")
    is_medsam = model_name in {"medsam", "medsam_tiled"}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    model_threshold = 0.5
    medsam_tile_size = 256
    medsam_stride = 192
    medsam_full_image = False

    if model_name in {"unet", "swin_unet", "transunet"}:
        if checkpoint is None:
            raise ValueError(f"--checkpoint is required for {model_name}")
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        image_size = image_size or int(state.get("image_size", 256))
        model_threshold = float(state.get("threshold", 0.5))
        model = load_torch_model(model_name, checkpoint, device)
    elif is_medsam:
        if sam_checkpoint is None:
            raise ValueError("--sam-checkpoint is required for medsam")
        if model_name != "medsam_tiled" and prompt_protocol != "oracle-box":
            raise ValueError(
                "For reproducible test evaluation use --prompt-protocol oracle-box; the report will mark it as an oracle-prompt result"
            )
        if model_name == "medsam_tiled":
            tuned_state = torch.load(sam_checkpoint, map_location="cpu", weights_only=True)
            if dataset is not None and tuned_state.get("dataset") != dataset:
                raise ValueError("MedSAM checkpoint dataset does not match evaluation dataset")
            model_threshold = float(tuned_state.get("threshold", 0.5))
            medsam_tile_size = int(tuned_state.get("tile_size", 256))
            medsam_stride = int(tuned_state.get("stride", 192))
            medsam_full_image = bool(tuned_state.get("full_image", medsam_tile_size <= 0))
    elif model_name == "otsu_enhanced":
        if dataset not in {"monuseg", "drive", "busi"}:
            raise ValueError("--dataset is required for otsu_enhanced")
        if image_size not in (None, SIZE):
            raise ValueError("Enhanced Otsu uses the frozen 256x256 inference resolution")
        config = load_config(dataset, otsu_config)
    elif model_name != "otsu":
        raise ValueError(f"Unknown model: {model_name}")

    eval_size = image_size or 256
    output_dir.mkdir(parents=True, exist_ok=True)
    case_rows = []
    for row in rows:
        image = Image.open(row["image"]).convert("RGB")
        truth = np.asarray(Image.open(row["mask"]).convert("L"), dtype=np.uint8) > 0
        target = (
            np.asarray(Image.fromarray(truth.astype(np.uint8) * 255).resize((eval_size, eval_size), Image.Resampling.NEAREST))
            > 0
        )

        if model_name == "otsu_enhanced":
            prediction = enhanced_otsu(image, dataset, config).astype(np.float32)
            save_prediction = (
                np.asarray(Image.fromarray(prediction.astype(np.uint8)).resize(image.size, Image.Resampling.NEAREST)) > 0
            )
        elif model_name == "otsu":
            resized = image.resize((eval_size, eval_size), Image.Resampling.BILINEAR)
            prediction = otsu_probability(resized)
            save_prediction = (
                np.asarray(
                    Image.fromarray((prediction >= 0.5).astype(np.uint8) * 255).resize(
                        image.size, Image.Resampling.NEAREST
                    )
                )
                > 0
            )
        elif model_name == "medsam_tiled":
            if medsam_full_image:
                raw_probability = medsam_tiled_probability(image, sam_checkpoint, device)
            else:
                raw_probability = medsam_tiled_probability(
                    image, sam_checkpoint, device, tile_size=medsam_tile_size, stride=medsam_stride
                )
            prediction = np.asarray(
                Image.fromarray(raw_probability.astype(np.float32), mode="F").resize(
                    (eval_size, eval_size), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
            save_prediction = raw_probability >= model_threshold
        elif is_medsam:
            box = target_box(truth)
            if box is None:
                raw_probability = np.zeros(truth.shape, dtype=np.float32)
            else:
                raw_probability = medsam_probability(image, sam_checkpoint, box, device)  # type: ignore[arg-type]
            prediction = np.asarray(
                Image.fromarray(raw_probability.astype(np.float32), mode="F").resize(
                    (eval_size, eval_size), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
            save_prediction = raw_probability >= 0.5
        else:
            raw_prob = torch_probability(model, image, eval_size, device)  # type: ignore[arg-type]
            if raw_prob.shape != (eval_size, eval_size):
                prediction = np.asarray(
                    Image.fromarray(raw_prob.astype(np.float32), mode="F").resize(
                        (eval_size, eval_size), Image.Resampling.BILINEAR
                    ),
                    dtype=np.float32,
                )
                save_prediction = raw_prob >= model_threshold
            else:
                prediction = raw_prob
                save_prediction = (
                    np.asarray(
                        Image.fromarray((prediction >= model_threshold).astype(np.uint8) * 255).resize(
                            image.size, Image.Resampling.NEAREST
                        )
                    )
                    > 0
                )

        active_th = model_threshold if model_name in {"medsam_tiled", "unet", "swin_unet", "transunet"} else 0.5
        evaluation_mask = prediction >= active_th
        valid_pixels = eval_size * eval_size
        if row.get("roi"):
            roi = np.asarray(Image.open(row["roi"]).convert("L").resize((eval_size, eval_size), Image.Resampling.NEAREST)) > 0
            evaluation_mask &= roi
            target &= roi
            valid_pixels = max(1, int(roi.sum()))
            if model_name != "medsam":
                native_roi = np.asarray(Image.open(row["roi"]).convert("L").resize(image.size, Image.Resampling.NEAREST)) > 0
                save_prediction &= native_roi

        metrics = binary_metrics(evaluation_mask, target)
        if model_name == "otsu_enhanced":
            save_prediction = (
                np.asarray(Image.fromarray(evaluation_mask.astype(np.uint8)).resize(image.size, Image.Resampling.NEAREST))
                > 0
            )

        fg_fraction = float(target.sum()) / float(valid_pixels)
        pred_pixels = int(evaluation_mask.sum())
        record: dict[str, object] = {
            "case_id": row["case_id"],
            "image": to_project_relative(Path(row["image"])),
            "category": row.get("category", ""),
            "fg_fraction": round(fg_fraction, 6),
            "pred_pixels": pred_pixels,
            **metrics,
        }
        if is_medsam:
            record["prompt_protocol"] = (
                ("image-only-full-frame" if medsam_full_image else "image-only-fixed-tiles")
                if model_name == "medsam_tiled"
                else "oracle-box-from-test-mask"
            )
        case_rows.append(record)
        stem = Path(row["image"]).stem
        Image.fromarray(evaluation_mask.astype(np.uint8) * 255).save(output_dir / f"{stem}_evaluation.png")
        Image.fromarray(save_prediction.astype(np.uint8) * 255).save(output_dir / f"{stem}_prediction.png")

    csv_path = output_dir / "per_case_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        fields = list(case_rows[0])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(case_rows)

    summary = _summarize_subset(case_rows)
    # Stratified breakdowns by lesion area fraction & category
    positive_rows = [r for r in case_rows if float(r["fg_fraction"]) > 0.0]
    empty_rows = [r for r in case_rows if float(r["fg_fraction"]) == 0.0]
    stratified = {
        "all": _summarize_subset(case_rows),
        "positive_all": _summarize_subset(positive_rows),
        "empty_normal": _summarize_subset(empty_rows),
        "micro_lt_3pct": _summarize_subset([r for r in positive_rows if float(r["fg_fraction"]) < 0.03]),
        "small_3_to_10pct": _summarize_subset([r for r in positive_rows if 0.03 <= float(r["fg_fraction"]) < 0.10]),
        "large_ge_10pct": _summarize_subset([r for r in positive_rows if float(r["fg_fraction"]) >= 0.10]),
    }
    categories = sorted({str(r.get("category", "")) for r in case_rows if r.get("category")})
    by_category = {cat: _summarize_subset([r for r in case_rows if r.get("category") == cat]) for cat in categories}

    prompt_proto = (
        ("image-only-full-frame" if medsam_full_image else "image-only-fixed-tiles")
        if model_name == "medsam_tiled"
        else ("oracle-box-from-test-mask" if is_medsam else "none")
    )
    summary.update(
        {
            "model": model_name,
            "cases": len(case_rows),
            "threshold": active_th,
            "prompt_protocol": prompt_proto,
            "averaging": "per-image macro average",
            "split_groups": len({r["case_id"] for r in rows}),
            "evaluation_region": "FOV where supplied, otherwise full image",
            "metrics_csv": to_project_relative(csv_path),
            "evaluation_size": eval_size,
            "hd95_unit": "resized pixels",
            "hd95_valid_cases": int(sum(np.isfinite(float(r["hd95"])) for r in case_rows)),
            "stratified_by_size": stratified,
            "by_category": by_category,
            "duration_seconds": time.perf_counter() - started,
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        }
    )
    if model_name == "otsu_enhanced":
        summary.update(
            {
                "dataset": dataset,
                "otsu_parameters": config,
                "prompt_protocol": "none",
                "inference_inputs": "image and dataset only; FOV inferred from image",
            }
        )
    if model_name == "medsam_tiled":
        summary.update(
            {
                "dataset": dataset,
                "threshold": model_threshold,
                "full_image": medsam_full_image,
                "tile_size": medsam_tile_size,
                "tile_stride": medsam_stride,
                "inference_inputs": "image only; fixed automatic box prompts",
                "checkpoint": to_project_relative(sam_checkpoint),
                "checkpoint_sha256": hashlib.sha256(sam_checkpoint.read_bytes()).hexdigest(),
                "threshold_source": "validation only",
                "test_labels_used_for_prompts": False,
            }
        )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8"
    )
    return summary
