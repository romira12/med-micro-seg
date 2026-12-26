from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data import read_manifest, to_project_relative
from .inference import _blend_window, _extract_rgb_tile, _tile_starts
from .metrics import binary_metrics
from .models import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def _dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    dims = (1, 2, 3)
    numerator = 2.0 * (probability * target).sum(dims) + 1.0
    denominator = probability.sum(dims) + target.sum(dims) + 1.0
    return 1.0 - (numerator / denominator).mean()


def _fast_flip_rot(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if random.random() < 0.5:
        img = img[:, ::-1]
        mask = mask[:, ::-1]
    if random.random() < 0.5:
        img = img[::-1, :]
        mask = mask[::-1, :]
    k = random.randint(0, 3)
    if k == 1:
        img = np.swapaxes(img, 0, 1)[:, ::-1]
        mask = np.swapaxes(mask, 0, 1)[:, ::-1]
    elif k == 2:
        img = img[::-1, ::-1]
        mask = mask[::-1, ::-1]
    elif k == 3:
        img = np.swapaxes(img, 0, 1)[::-1, :]
        mask = np.swapaxes(mask, 0, 1)[::-1, :]
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)


@torch.no_grad()
def _gpu_batch_augment(image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GPU photometric & scale-crop jitter (<0.2ms per batch)."""
    b, _, h, w = image.shape
    device = image.device

    # Random batch zoom-in crop (60% probability)
    if random.random() < 0.6:
        scale = random.uniform(0.84, 1.0)
        ch, cw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
        if ch < h or cw < w:
            y0 = random.randint(0, h - ch)
            x0 = random.randint(0, w - cw)
            image = F.interpolate(image[:, :, y0:y0 + ch, x0:x0 + cw], size=(h, w), mode="bilinear", align_corners=False)
            mask = F.interpolate(mask[:, :, y0:y0 + ch, x0:x0 + cw], size=(h, w), mode="nearest")

    # Per-sample photometric jitter (contrast, brightness, gamma, mild noise)
    gamma = torch.empty((b, 1, 1, 1), device=device).uniform_(0.88, 1.14)
    contrast = torch.empty((b, 1, 1, 1), device=device).uniform_(0.86, 1.14)
    brightness = torch.empty((b, 1, 1, 1), device=device).uniform_(-0.07, 0.07)

    img = image.clamp(1e-5, 1.0).pow(gamma)
    mean = img.mean(dim=(2, 3), keepdim=True)
    img = (img - mean) * contrast + mean + brightness
    if random.random() < 0.3:
        img = img + torch.randn_like(img) * 0.015
    return img.clamp_(0.0, 1.0), mask


class CachedFullImageDataset(Dataset):
    """In-memory resized full-image dataset for fast global segmentation training."""

    def __init__(self, rows: list[dict[str, str]], image_size: int = 256, augment: bool = False):
        self.image_size = image_size
        self.augment = augment
        self.items: list[tuple[np.ndarray, np.ndarray, str]] = []
        for row in rows:
            with Image.open(row["image"]) as im_src:
                im = im_src.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
            with Image.open(row["mask"]) as m_src:
                msk = m_src.convert("L").resize((image_size, image_size), Image.Resampling.NEAREST)
            img_arr = np.asarray(im, dtype=np.float32) / 255.0
            msk_arr = (np.asarray(msk, dtype=np.uint8) > 0).astype(np.float32)
            self.items.append((img_arr, msk_arr, row["case_id"]))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        img, mask, case_id = self.items[index]
        if self.augment:
            img, mask = _fast_flip_rot(img, mask)
        return {
            "image": torch.from_numpy(img.transpose(2, 0, 1)),
            "mask": torch.from_numpy(mask[None]),
            "case_id": case_id,
        }


class CachedPatchDataset(Dataset):
    """Native-resolution patch dataset preserving 1-2 px capillaries & dense nuclei."""

    def __init__(self, rows: list[dict[str, str]], tile_size: int = 256, patches_per_image: int = 12):
        self.tile_size = tile_size
        self.patches_per_image = patches_per_image
        self.records: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
        for row in rows:
            with Image.open(row["image"]) as im_src:
                rgb = np.asarray(im_src.convert("RGB"), dtype=np.float32) / 255.0
            with Image.open(row["mask"]) as m_src:
                m_pil = m_src.convert("L")
                if m_pil.size != (rgb.shape[1], rgb.shape[0]):
                    m_pil = m_pil.resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)
                mask = (np.asarray(m_pil, dtype=np.uint8) > 0).astype(np.float32)
            if row.get("roi"):
                with Image.open(row["roi"]) as r_src:
                    r_pil = r_src.convert("L")
                    if r_pil.size != (rgb.shape[1], rgb.shape[0]):
                        r_pil = r_pil.resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)
                    roi = np.asarray(r_pil, dtype=np.uint8) > 0
                mask = mask * roi.astype(np.float32)
            h, w = rgb.shape[:2]
            if h < tile_size or w < tile_size:
                pad_h, pad_w = max(0, tile_size - h), max(0, tile_size - w)
                rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
                mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
            fg_coords = np.argwhere(mask > 0.5)
            self.records.append((rgb, mask, fg_coords, row["case_id"]))

    def __len__(self) -> int:
        return len(self.records) * self.patches_per_image

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        rgb, mask, fg_coords, case_id = self.records[index // self.patches_per_image]
        h, w = rgb.shape[:2]
        ts = self.tile_size
        if len(fg_coords) > 0 and random.random() < 0.65:
            cy, cx = fg_coords[random.randint(0, len(fg_coords) - 1)]
            jitter = ts // 3
            y0 = min(max(0, int(cy) - ts // 2 + random.randint(-jitter, jitter)), h - ts)
            x0 = min(max(0, int(cx) - ts // 2 + random.randint(-jitter, jitter)), w - ts)
        else:
            y0 = random.randint(0, h - ts)
            x0 = random.randint(0, w - ts)
        patch_img, patch_msk = _fast_flip_rot(rgb[y0:y0 + ts, x0:x0 + ts], mask[y0:y0 + ts, x0:x0 + ts])
        return {
            "image": torch.from_numpy(patch_img.transpose(2, 0, 1)),
            "mask": torch.from_numpy(patch_msk[None]),
            "case_id": case_id,
        }


def _prepare_val_cache(val_rows: list[dict[str, str]], eval_size: int, tiled: bool, stride: int):
    """Pre-decode all validation images, tiles, truth masks, and ROIs once in RAM."""
    cache = []
    win = _blend_window(eval_size)
    for row in val_rows:
        with Image.open(row["image"]) as im_src:
            image = im_src.convert("RGB")
        with Image.open(row["mask"]) as m_src:
            truth_256 = (
                np.asarray(m_src.convert("L").resize((eval_size, eval_size), Image.Resampling.NEAREST), dtype=np.uint8)
                > 0
            )
        if row.get("roi"):
            with Image.open(row["roi"]) as r_src:
                roi_256 = (
                    np.asarray(r_src.convert("L").resize((eval_size, eval_size), Image.Resampling.NEAREST), dtype=np.uint8)
                    > 0
                )
        else:
            roi_256 = np.ones((eval_size, eval_size), dtype=bool)

        if not tiled:
            arr = np.asarray(image.resize((eval_size, eval_size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            cache.append({"tensor": arr.transpose(2, 0, 1), "truth": truth_256 & roi_256, "roi": roi_256})
        else:
            rgb = np.asarray(image, dtype=np.float32) / 255.0
            h, w = rgb.shape[:2]
            coords, tiles = [], []
            for y in _tile_starts(h, eval_size, stride):
                for x in _tile_starts(w, eval_size, stride):
                    crop, ch, cw = _extract_rgb_tile(rgb, x, y, eval_size)
                    coords.append((x, y, ch, cw))
                    tiles.append(crop.transpose(2, 0, 1))
            cache.append({
                "tiles": np.stack(tiles),
                "coords": coords,
                "shape": (h, w),
                "win": win,
                "truth": truth_256 & roi_256,
                "roi": roi_256,
            })
    return cache


@torch.inference_mode()
def _fast_val_score(
    model: nn.Module,
    val_cache: list[dict],
    eval_size: int,
    device: torch.device,
    tiled: bool,
    search_threshold: bool,
) -> tuple[float, float]:
    model.eval()
    use_amp = device.type == "cuda"
    probs_256: list[np.ndarray] = []

    if not tiled:
        all_imgs = np.stack([item["tensor"] for item in val_cache])
        for start in range(0, len(all_imgs), 32):
            batch = torch.from_numpy(all_imgs[start:start + 32]).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                p = torch.sigmoid(model(batch))[:, 0].float().cpu().numpy()
            probs_256.extend(list(p))
    else:
        for item in val_cache:
            tiles = item["tiles"]
            h, w = item["shape"]
            win = item["win"]
            accum = np.zeros((h, w), dtype=np.float64)
            weights = np.zeros((h, w), dtype=np.float64)
            for start in range(0, len(tiles), 25):
                batch = torch.from_numpy(tiles[start:start + 25]).to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    p_batch = torch.sigmoid(model(batch))[:, 0].float().cpu().numpy()
                for prob, (x, y, ch, cw) in zip(p_batch, item["coords"][start:start + 25]):
                    wp = win[:ch, :cw]
                    accum[y:y + ch, x:x + cw] += prob[:ch, :cw] * wp
                    weights[y:y + ch, x:x + cw] += wp
            stitched = torch.from_numpy((accum / np.maximum(weights, 1e-8)).astype(np.float32))[None, None]
            p256 = F.interpolate(stitched, size=(eval_size, eval_size), mode="bilinear", align_corners=False)[0, 0].numpy()
            probs_256.append(p256)

    thresholds = np.linspace(0.30, 0.70, 9) if search_threshold else np.array([0.50])
    best_th, best_dice = 0.50, -1.0
    for th in thresholds:
        fth = float(th)
        dices = []
        for prob, item in zip(probs_256, val_cache):
            pred = (prob >= fth) & item["roi"]
            target = item["truth"]
            tp = int(np.logical_and(pred, target).sum())
            denom = int(pred.sum()) + int(target.sum())
            dices.append((2.0 * tp / denom) if denom else 1.0)
        score = float(np.mean(dices))
        if score > best_dice or (np.isclose(score, best_dice) and abs(fth - 0.5) < abs(best_th - 0.5)):
            best_dice = score
            best_th = float(round(fth, 2))
    return best_dice, best_th


def train_model(
    manifest: Path,
    model_name: str,
    checkpoint: Path,
    image_size: int = 256,
    epochs: int = 40,
    batch_size: int = 12,
    learning_rate: float = 5e-4,
    seed: int = 42,
    patience: int = 12,
    workers: int = 0,
    pretrained: bool = True,
    tiled: bool = False,
    stride: int = 192,
    patches_per_image: int = 12,
    search_threshold: bool = True,
) -> dict[str, object]:
    if model_name not in {"unet", "swin_unet", "transunet"}:
        raise ValueError("Trainable model must be unet, swin_unet, or transunet")
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_rows = read_manifest(manifest, "train")
    val_rows = read_manifest(manifest, "val")

    if tiled:
        train_data: Dataset = CachedPatchDataset(train_rows, tile_size=image_size, patches_per_image=patches_per_image)
    else:
        train_data = CachedFullImageDataset(train_rows, image_size=image_size, augment=True)

    val_cache = _prepare_val_cache(val_rows, image_size, tiled=tiled, stride=stride)
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        drop_last=len(train_data) > batch_size,
    )

    model = build_model(model_name, pretrained=pretrained).to(device)
    model._checkpoint_meta = {"tiled": tiled, "tile_size": image_size, "stride": stride}
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    warmup_epochs = min(3, max(1, epochs // 10))
    def lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(warmup_epochs)
        progress = (ep_idx - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    bce = nn.BCEWithLogitsLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_dice, best_threshold, stale, best_epoch = -1.0, 0.50, 0, 0
    history: list[dict[str, float]] = []
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            if use_amp:
                image, mask = _gpu_batch_augment(image, mask)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(image)
                loss = 0.5 * bce(logits, mask) + 0.5 * _dice_loss(logits, mask)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))

        scheduler.step()
        val_dice, val_th = _fast_val_score(
            model, val_cache, image_size, device, tiled=tiled, search_threshold=search_threshold
        )
        cur_lr = float(optimizer.param_groups[0]["lr"])
        epoch_result = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_dice": val_dice,
            "val_threshold": val_th,
            "lr": cur_lr,
        }
        history.append(epoch_result)
        print(
            f"[{model_name}] epoch {epoch:03d}/{epochs} loss={epoch_result['train_loss']:.4f} "
            f"val_dice={val_dice:.4f} th={val_th:.2f} lr={cur_lr:.2e}",
            flush=True,
        )
        if val_dice > best_dice + 1e-7:
            best_dice, best_threshold, stale, best_epoch = val_dice, val_th, 0, epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_name": model_name,
                    "model_config": getattr(model, "config", None),
                    "image_size": image_size,
                    "tiled": tiled,
                    "tile_size": image_size,
                    "stride": stride,
                    "threshold": best_threshold,
                    "seed": seed,
                    "best_val_dice": best_dice,
                    "best_epoch": best_epoch,
                },
                checkpoint,
            )
        else:
            stale += 1
            if stale >= patience:
                break

    history_path = checkpoint.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    result = {
        "best_val_dice": best_dice,
        "best_val_threshold": best_threshold,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "checkpoint": to_project_relative(checkpoint),
        "history": to_project_relative(history_path),
        "duration_seconds": time.perf_counter() - started,
        "model": model_name,
        "model_config": getattr(model, "config", None),
        "pretrained": pretrained,
        "tiled": tiled,
        "tile_size": image_size,
        "stride": stride if tiled else None,
        "patches_per_image": patches_per_image if tiled else None,
        "image_size": image_size,
        "epochs_requested": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "patience": patience,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "train_images": len(train_rows),
        "val_images": len(val_rows),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    checkpoint.with_suffix(".run.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
