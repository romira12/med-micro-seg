"""Patch-level MedSAM fine-tuning for dense semantic masks.

The frozen MedSAM image and prompt encoders are shared with the official
inference path. Training prompts are fixed tile-boundary boxes, so inference
can use the same image-only prompts without ground-truth masks.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
import copy
import gc
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data import PROJECT_ROOT, read_manifest, to_project_relative
from .inference import _medsam_model
from .metrics import binary_metrics

INPUT_SIZE = 1024
DECODER_SIZE = 256


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if tile_size < 1 or stride < 1 or stride > tile_size:
        raise ValueError("tile_size and stride must be positive and stride <= tile_size")
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    final_start = length - tile_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def _extract_tile(array: np.ndarray, x: int, y: int, tile_size: int, is_mask: bool) -> np.ndarray:
    height, width = array.shape[:2]
    tile = array[y:min(y + tile_size, height), x:min(x + tile_size, width)]
    pad_h = tile_size - tile.shape[0]
    pad_w = tile_size - tile.shape[1]
    if pad_h or pad_w:
        padding = ((0, pad_h), (0, pad_w)) + (((0, 0),) if tile.ndim == 3 else ())
        tile = np.pad(tile, padding, mode="constant", constant_values=0) if is_mask else np.pad(tile, padding, mode="edge")
    return tile


def _resize_label(mask: np.ndarray) -> torch.Tensor:
    pil = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    small = pil.resize((DECODER_SIZE, DECODER_SIZE), Image.Resampling.NEAREST)
    return torch.from_numpy((np.asarray(small, dtype=np.uint8) > 0).astype(np.float32)[None])


def _preprocess_medsam_tile(rgb_tile: np.ndarray, device: torch.device, channelwise: bool = False, gpu_bicubic: bool = False) -> torch.Tensor:
    if gpu_bicubic:
        t = torch.from_numpy(rgb_tile).to(device=device, dtype=torch.float32).permute(2, 0, 1)[None]
        resized_t = F.interpolate(t, size=(INPUT_SIZE, INPUT_SIZE), mode="bicubic", align_corners=False).clamp(float(rgb_tile.min()), float(rgb_tile.max())).round()
        low = resized_t.amin(dim=(1, 2, 3), keepdim=True)
        high = resized_t.amax(dim=(1, 2, 3), keepdim=True)
        return (resized_t - low) / (high - low).clamp_min(1e-8)

    from skimage.transform import resize

    if channelwise:
        # The channel axis has unit scale. Independent 2D cubic interpolation
        # avoids costly 3D spline work; retain the original GLOBAL clipping.
        resized = np.stack([resize(rgb_tile[..., c], (INPUT_SIZE, INPUT_SIZE),
            order=3, preserve_range=True, anti_aliasing=True, clip=False) for c in range(3)], axis=-1)
        resized = np.clip(resized, rgb_tile.min(), rgb_tile.max()).astype(np.uint8)
    else:
        resized = resize(rgb_tile, (INPUT_SIZE, INPUT_SIZE), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)
    values = resized.astype(np.float32)
    low, high = float(values.min()), float(values.max())
    normalized = (values - low) / max(high - low, 1e-8)
    return torch.from_numpy(normalized.transpose(2, 0, 1)[None]).to(device=device, dtype=torch.float32)


def _apply_random_flip(image: np.ndarray, mask: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    # All transforms preserve the original pixels and label geometry.
    if rng.random() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    if rng.random() < 0.5:
        image, mask = image[::-1, :], mask[::-1, :]
    if rng.random() < 0.5:
        image, mask = image.transpose(1, 0, 2), mask.transpose(1, 0)
    return image.copy(), mask.copy()


def _box_tensor(batch_size: int, device: torch.device) -> torch.Tensor:
    box = torch.tensor([0.0, 0.0, float(INPUT_SIZE), float(INPUT_SIZE)], device=device)
    return box.reshape(1, 1, 4).expand(batch_size, -1, -1).contiguous()


def _encode_tile(model: torch.nn.Module, image: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = _preprocess_medsam_tile(
        image, device,
        getattr(model, "channelwise_resize", False),
        getattr(model, "gpu_bicubic", False),
    )
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda" and getattr(model, "encoder_amp", False)):
        embedding = model.image_encoder(tensor)
    return embedding[0].detach().to(device="cpu", dtype=torch.float16)


def _fresh_model(checkpoint: Path, device: torch.device):
    from segment_anything import sam_model_registry
    model = sam_model_registry["vit_b"]()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    gc.collect()
    return model.to(device).eval()


def _embedding(item):
    value = item["embedding"]
    if isinstance(value, str):
        return torch.from_numpy(np.load(value)).float()
    return value.float()


def _load_image_and_mask(row: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(row["image"]) as source:
        image = np.asarray(source.convert("RGB"), dtype=np.uint8)
    with Image.open(row["mask"]) as source:
        label_image = source.convert("L")
        if label_image.size != (image.shape[1], image.shape[0]):
            label_image = label_image.resize((image.shape[1], image.shape[0]), Image.Resampling.NEAREST)
        mask = np.asarray(label_image, dtype=np.uint8) > 0
    return image, mask


def _cache_rows(
    rows: list[dict[str, str]], model: torch.nn.Module, device: torch.device,
    tile_size: int, stride: int, augment: bool, rng: random.Random,
    cache_dir: Path | None = None, full_image: bool = False,
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    cached: list[dict[str, Any]] = []
    groups: list[list[int]] = []
    model.image_encoder.eval()
    for row_number, row in enumerate(rows, 1):
        if row_number == 1 or row_number % 25 == 0 or row_number == len(rows):
            print(f"Cache {row_number}/{len(rows)} {row['case_id']}", flush=True)
        image, mask = _load_image_and_mask(row)
        height, width = mask.shape
        image_indices: list[int] = []
        if full_image:
            views = [(image, mask)]
            if augment:
                views.append((image[:, ::-1].copy(), mask[:, ::-1].copy()))
            for v_img, v_msk in views:
                embedding = _encode_tile(model, v_img, device)
                if cache_dir is not None:
                    cache_path = cache_dir / f"{len(cached):06d}.npy"
                    np.save(cache_path, embedding.numpy())
                    embedding = str(cache_path)
                cached.append({
                    "embedding": embedding,
                    "target": _resize_label(v_msk),
                    "row": row,
                    "x": 0,
                    "y": 0,
                    "tile_size": 0,
                    "width": width,
                    "height": height,
                    "full_image": True,
                })
                image_indices.append(len(cached) - 1)
            groups.append(image_indices)
            continue

        for y in _tile_starts(height, tile_size, stride):
            for x in _tile_starts(width, tile_size, stride):
                image_tile = _extract_tile(image, x, y, tile_size, is_mask=False)
                mask_tile = _extract_tile(mask.astype(np.uint8), x, y, tile_size, is_mask=True) > 0
                if augment:
                    image_tile, mask_tile = _apply_random_flip(image_tile, mask_tile, rng)
                embedding = _encode_tile(model, image_tile, device)
                if cache_dir is not None:
                    cache_path = cache_dir / f"{len(cached):06d}.npy"
                    np.save(cache_path, embedding.numpy())
                    embedding = str(cache_path)
                cached.append({
                    "embedding": embedding,
                    "target": _resize_label(mask_tile),
                    "row": row,
                    "x": x,
                    "y": y,
                    "tile_size": tile_size,
                    "width": min(tile_size, width - x),
                    "height": min(tile_size, height - y),
                })
                image_indices.append(len(cached) - 1)
        groups.append(image_indices)
    return cached, groups


def _decode_independent(model, embeddings, image_pe, sparse, dense):
    # SAM batches prompts for ONE image. Independent images must be decoded
    # separately; passing B images and B prompts would expand to B squared.
    outputs = [model.mask_decoder(
        image_embeddings=embeddings[i:i+1], image_pe=image_pe,
        sparse_prompt_embeddings=sparse[i:i+1],
        dense_prompt_embeddings=dense[i:i+1], multimask_output=False,
    )[0] for i in range(len(embeddings))]
    return torch.cat(outputs, dim=0)


def _predict_from_embeddings(
    model: torch.nn.Module, items: list[dict[str, Any]], image_pe: torch.Tensor,
    device: torch.device, batch_size: int = 1,
) -> list[np.ndarray]:
    probabilities: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            batch_items = items[start:start + batch_size]
            embeddings = torch.stack([_embedding(item) for item in batch_items]).to(device)
            boxes = _box_tensor(len(batch_items), device)
            sparse, dense = model.prompt_encoder(points=None, boxes=boxes, masks=None)
            logits = _decode_independent(model, embeddings, image_pe, sparse, dense)
            probs = torch.sigmoid(logits)
            for offset, item in enumerate(batch_items):
                if item.get("full_image"):
                    tile_prob = F.interpolate(
                        probs[offset:offset + 1], size=(item["height"], item["width"]),
                        mode="bilinear", align_corners=False,
                    )[0, 0]
                else:
                    size = item.get("tile_size", DECODER_SIZE)
                    tile_prob = F.interpolate(
                        probs[offset:offset + 1], size=(size, size),
                        mode="bilinear", align_corners=False,
                    )[0, 0, :item["height"], :item["width"]]
                probabilities.append(tile_prob.cpu().numpy().astype(np.float32))
    return probabilities


def _stitch_image(items: list[dict[str, Any]], probabilities: list[np.ndarray], image_shape: tuple[int, int]) -> np.ndarray:
    height, width = image_shape
    accum = np.zeros((height, width), dtype=np.float64)
    counts = np.zeros((height, width), dtype=np.float32)
    for item, probability in zip(items, probabilities):
        x, y = item["x"], item["y"]
        tile_h, tile_w = item["height"], item["width"]
        accum[y:y + tile_h, x:x + tile_w] += probability[:tile_h, :tile_w]
        counts[y:y + tile_h, x:x + tile_w] += 1.0
    return (accum / np.maximum(counts, 1.0)).astype(np.float32)


def _predict_validation_images(
    model: torch.nn.Module, cached: list[dict[str, Any]], groups: list[list[int]],
    rows: list[dict[str, str]], device: torch.device, tile_size: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    image_pe = model.prompt_encoder.get_dense_pe()
    result = []
    for row, indices in zip(rows, groups):
        items = [cached[index] for index in indices]
        probabilities = _predict_from_embeddings(model, items, image_pe, device)
        image, truth = _load_image_and_mask(row)
        pred = _stitch_image(items, probabilities, truth.shape)
        if row.get("roi"):
            with Image.open(row["roi"]) as source:
                roi_img = source.convert("L")
                if roi_img.size != (truth.shape[1], truth.shape[0]):
                    roi_img = roi_img.resize((truth.shape[1], truth.shape[0]), Image.Resampling.NEAREST)
                roi = np.asarray(roi_img) > 0
        else:
            roi = np.ones(truth.shape, dtype=bool)
        result.append((pred, truth, roi))
    return result


def _best_threshold(records: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[float, float]:
    best_threshold, best_dice = 0.5, -1.0
    for threshold in np.linspace(0.10, 0.90, 17):
        scores = []
        for prob, truth, roi in records:
            pred, target = (prob >= threshold) & roi, truth & roi
            denominator = int(pred.sum()) + int(target.sum())
            scores.append(2.0 * int((pred & target).sum()) / denominator if denominator else 1.0)
        mean_score = float(np.mean(scores)) if scores else float("nan")
        if mean_score > best_dice or (np.isclose(mean_score, best_dice) and threshold > best_threshold):
            best_threshold, best_dice = float(threshold), mean_score
    return best_threshold, best_dice


@lru_cache(maxsize=2)
def _finetuned_model(base_checkpoint: str, tuned_checkpoint: str, device_name: str, model_type: str = "vit_b"):
    # Do not mutate the cached base model: the UI may switch between distinct
    # dataset-specific fine-tunes in one process.
    model = _fresh_model(Path(base_checkpoint), torch.device(device_name))
    state = torch.load(tuned_checkpoint, map_location="cpu", weights_only=True)
    if "mask_decoder" not in state:
        raise ValueError("Fine-tuned MedSAM checkpoint must contain a 'mask_decoder' state dict")
    model.encoder_amp = bool(state.get("encoder_amp", False))
    model.channelwise_resize = bool(state.get("channelwise_resize", False))
    model.gpu_bicubic = bool(state.get("gpu_bicubic", state.get("full_image", False)))
    model.mask_decoder.load_state_dict(state["mask_decoder"], strict=True)
    model.eval()
    return model


@torch.inference_mode()
def medsam_tiled_probability(
    image: Image.Image,
    checkpoint: Path,
    device: torch.device,
    tile_size: int | None = None,
    stride: int | None = None,
    base_checkpoint: Path | None = None,
) -> np.ndarray:
    """Predict a semantic mask from an image using fixed image-only tile boxes.

    If ``base_checkpoint`` is omitted, its path is read from the fine-tuning
    checkpoint metadata. The returned probabilities have the source image size.
    """
    checkpoint = Path(checkpoint).resolve()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    full_image = bool(state.get("full_image", False))
    tile_size = int(state.get("tile_size", 256)) if tile_size is None else tile_size
    stride = int(state.get("stride", 192)) if stride is None else stride
    if tile_size <= 0:
        full_image = True
    base_value = base_checkpoint if base_checkpoint is not None else state.get("base_checkpoint")
    if not base_value:
        raise FileNotFoundError("Provide the official MedSAM base checkpoint or store its path in the fine-tuned checkpoint")
    base = Path(base_value)
    if not base.is_absolute():
        base = (PROJECT_ROOT / base).resolve()
    elif not base.is_file():
        fallback = (PROJECT_ROOT / "checkpoints" / base.name).resolve()
        if fallback.is_file():
            base = fallback
    if not base.is_file():
        raise FileNotFoundError(base)
    model = _finetuned_model(str(base), str(checkpoint), str(device), "vit_b")
    model.eval()
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    height, width = rgb.shape[:2]
    if full_image:
        item = {
            "embedding": _encode_tile(model, rgb, device),
            "x": 0,
            "y": 0,
            "tile_size": 0,
            "width": width,
            "height": height,
            "full_image": True,
        }
        return _predict_from_embeddings(model, [item], model.prompt_encoder.get_dense_pe(), device)[0]
    image_items: list[dict[str, Any]] = []
    for y in _tile_starts(height, tile_size, stride):
        for x in _tile_starts(width, tile_size, stride):
            tile = _extract_tile(rgb, x, y, tile_size, is_mask=False)
            image_items.append({
                "embedding": _encode_tile(model, tile, device),
                "x": x, "y": y,
                "tile_size": tile_size,
                    "width": min(tile_size, width - x),
                "height": min(tile_size, height - y),
            })
    probabilities = _predict_from_embeddings(model, image_items, model.prompt_encoder.get_dense_pe(), device)
    return _stitch_image(image_items, probabilities, (height, width))


def train_medsam(
    manifest: Path,
    base_checkpoint: Path,
    output_checkpoint: Path,
    dataset: str,
    tile_size: int = 256,
    stride: int = 192,
    epochs: int = 20,
    batch_size: int = 2,
    learning_rate: float = 1e-4,
    seed: int = 42,
    patience: int = 6,
    encoder_amp: bool = False,
    channelwise_resize: bool = False,
    full_image: bool = False,
    cleanup_cache: bool = True,
    in_memory_cache: bool = False,
) -> dict[str, Any]:
    """Fine-tune only MedSAM's mask decoder using train/validation splits."""
    if tile_size <= 0:
        full_image = True
    if not full_image and (tile_size < 32 or stride < 1 or stride > tile_size):
        raise ValueError("Require tile_size >= 32 and 1 <= stride <= tile_size")
    if epochs < 1 or batch_size < 1 or patience < 1:
        raise ValueError("epochs, batch_size, and patience must be positive")
    manifest = Path(manifest).resolve()
    base_checkpoint = Path(base_checkpoint).resolve()
    output_checkpoint = Path(output_checkpoint).resolve()
    if not base_checkpoint.is_file():
        raise FileNotFoundError(base_checkpoint)
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_rows = read_manifest(manifest, "train")
    val_rows = read_manifest(manifest, "val")
    model = _fresh_model(base_checkpoint, device)
    model.encoder_amp = encoder_amp
    model.channelwise_resize = channelwise_resize
    model.gpu_bicubic = full_image
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.mask_decoder.parameters():
        parameter.requires_grad_(True)
    if not train_rows or not val_rows:
        raise ValueError("Nonempty train and validation splits are required")
    model.eval()
    model.mask_decoder.train()

    started = time.perf_counter()
    cache_root = None if in_memory_cache else (output_checkpoint.parent / "embedding_cache")
    train_cache, train_groups = _cache_rows(train_rows, model, device, tile_size, stride, True, rng, None if cache_root is None else (cache_root / "train"), full_image=full_image)
    val_cache, val_groups = _cache_rows(val_rows, model, device, tile_size, stride, False, rng, None if cache_root is None else (cache_root / "val"), full_image=full_image)
    image_pe = model.prompt_encoder.get_dense_pe()
    optimizer = torch.optim.AdamW(model.mask_decoder.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=learning_rate * 0.05)
    history: list[dict[str, float]] = []
    best_dice, best_threshold, best_epoch, stale = -1.0, 0.5, 0, 0
    best_decoder: dict[str, torch.Tensor] | None = None
    sample_count = max(1, int(round(np.mean([len(group) for group in train_groups]))))

    for epoch in range(1, epochs + 1):
        model.eval()
        model.mask_decoder.train()
        selected: list[int] = []
        for group in train_groups:
            if len(group) >= sample_count:
                selected.extend(rng.sample(group, sample_count))
            else:
                selected.extend(rng.choices(group, k=sample_count))
        rng.shuffle(selected)
        losses: list[float] = []
        for offset in range(0, len(selected), batch_size):
            batch_items = [train_cache[index] for index in selected[offset:offset + batch_size]]
            embeddings = torch.stack([_embedding(item) for item in batch_items]).to(device)
            target = torch.stack([item["target"] for item in batch_items]).to(device)
            boxes = _box_tensor(len(batch_items), device)
            with torch.no_grad():
                sparse, dense = model.prompt_encoder(points=None, boxes=boxes, masks=None)
            logits = _decode_independent(model, embeddings, image_pe, sparse, dense)
            if logits.shape[-2:] != target.shape[-2:]:
                logits = F.interpolate(logits, size=target.shape[-2:], mode="bilinear", align_corners=False)
            probability = torch.sigmoid(logits)
            bce = F.binary_cross_entropy_with_logits(logits, target)
            dims = (1, 2, 3)
            dice = 1 - ((2 * (probability * target).sum(dims) + 1) / (probability.sum(dims) + target.sum(dims) + 1)).mean()
            loss = 0.5 * bce + 0.5 * dice
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        scheduler.step()
        val_records = _predict_validation_images(model, val_cache, val_groups, val_rows, device, tile_size)
        threshold, val_dice = _best_threshold(val_records)
        result = {"epoch": float(epoch), "train_loss": float(np.mean(losses)), "val_dice": val_dice, "val_threshold": threshold}
        history.append(result)
        output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        output_checkpoint.with_suffix(".history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"MedSAM decoder epoch {epoch:03d}/{epochs} loss={result['train_loss']:.4f} val_dice={val_dice:.4f} threshold={threshold:.2f}")
        if val_dice > best_dice + 1e-8:
            best_dice, best_threshold, best_epoch, stale = val_dice, threshold, epoch, 0
            best_decoder = {key: value.detach().cpu().clone() for key, value in model.mask_decoder.state_dict().items()}
            output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "channelwise_resize": channelwise_resize,
                "gpu_bicubic": full_image,
                "encoder_amp": encoder_amp,
                "mask_decoder": best_decoder,
                "base_checkpoint": to_project_relative(base_checkpoint),
                "dataset": dataset,
                "full_image": full_image,
                "tile_size": 0 if full_image else tile_size,
                "stride": 0 if full_image else stride,
                "input_size": INPUT_SIZE,
                "decoder_size": DECODER_SIZE,
                "threshold": best_threshold,
                "best_val_dice": best_dice,
                "best_epoch": best_epoch,
                "seed": seed,
            }, output_checkpoint)
        else:
            stale += 1
            if stale >= patience:
                break

    if best_decoder is None:
        raise RuntimeError("Fine-tuning did not produce a best checkpoint")
    model.mask_decoder.load_state_dict(best_decoder, strict=True)
    summary: dict[str, Any] = {
        "channelwise_resize": channelwise_resize,
        "encoder_amp": encoder_amp,
        "model": "medsam_tiled_finetuned",
        "dataset": dataset,
        "checkpoint": str(output_checkpoint),
        "base_checkpoint": str(base_checkpoint),
        "best_epoch": best_epoch,
        "best_val_dice": best_dice,
        "val_threshold": best_threshold,
        "epochs_ran": len(history),
        "epochs_requested": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "patience": patience,
        "tile_size": tile_size,
        "stride": stride,
        "train_images": len(train_rows),
        "val_images": len(val_rows),
        "train_tiles_cached": len(train_cache),
        "train_tiles_sampled_per_image_epoch": sample_count,
        "val_tiles_cached": len(val_cache),
        "training_protocol": "frozen image_encoder and prompt_encoder; train mask_decoder; image-only full-tile box prompts",
        "empty_training_tiles_retained": True,
        "embedding_cache_storage": "project-local float16 NPY files",
        "augmentation": "one seeded random flip/transpose per cached training tile",
        "test_split_used": False,
        "duration_seconds": time.perf_counter() - started,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "base_checkpoint_sha256": hashlib.sha256(base_checkpoint.read_bytes()).hexdigest(),
        "torch_version": torch.__version__,
    }
    if cleanup_cache and cache_root is not None and cache_root.exists():
        import shutil
        shutil.rmtree(cache_root, ignore_errors=True)
    output_checkpoint.with_suffix(".history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    output_checkpoint.with_suffix(".run.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
