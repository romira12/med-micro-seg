from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .models import build_model


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def _extract_rgb_tile(rgb: np.ndarray, x: int, y: int, tile_size: int) -> tuple[np.ndarray, int, int]:
    h, w = rgb.shape[:2]
    crop = rgb[y:min(y + tile_size, h), x:min(x + tile_size, w)]
    ch, cw = crop.shape[:2]
    if ch < tile_size or cw < tile_size:
        crop = np.pad(crop, ((0, tile_size - ch), (0, tile_size - cw), (0, 0)), mode="edge")
    return crop, ch, cw


def _blend_window(tile_size: int) -> np.ndarray:
    # Smooth interior weighting avoids grid seams while remaining strictly positive at borders.
    coords = np.linspace(0.0, np.pi, tile_size, dtype=np.float32)
    w1d = 0.25 + 0.75 * np.sin(coords)
    return np.outer(w1d, w1d).astype(np.float32)


def otsu_probability(image: Image.Image) -> np.ndarray:
    """Return a raw grayscale Otsu foreground mask as float probabilities."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    gray = np.dot(rgb[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    prob = hist / max(hist.sum(), 1)
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    total = mu[-1]
    denominator = omega * (1 - omega)
    score = np.zeros(256, dtype=np.float64)
    valid = denominator > 0
    score[valid] = (total * omega[valid] - mu[valid]) ** 2 / denominator[valid]
    threshold = int(np.argmax(score))
    dark = gray <= threshold
    bright = ~dark
    return (dark if dark.mean() <= bright.mean() else bright).astype(np.float32)


def load_torch_model(name: str, checkpoint: Path, device: torch.device) -> torch.nn.Module:
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model_config = state.get("model_config") if isinstance(state, dict) else None
    model = build_model(name, config=model_config)
    weights = state.get("model", state) if isinstance(state, dict) else state
    model.load_state_dict(weights)
    if isinstance(state, dict):
        model._checkpoint_meta = {k: v for k, v in state.items() if k != "model"}
    else:
        model._checkpoint_meta = {}
    model.to(device).eval()
    return model


@torch.inference_mode()
def torch_probability(
    model: torch.nn.Module,
    image: Image.Image,
    image_size: int,
    device: torch.device,
    tiled: bool | None = None,
    stride: int | None = None,
) -> np.ndarray:
    meta = getattr(model, "_checkpoint_meta", {})
    use_tiled = bool(meta.get("tiled", False)) if tiled is None else tiled
    if not use_tiled:
        resized = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array.transpose(2, 0, 1)[None]).to(device)
        return torch.sigmoid(model(tensor))[0, 0].float().cpu().numpy()

    tile_size = int(meta.get("tile_size", image_size))
    tile_stride = int(stride or meta.get("stride", max(tile_size * 3 // 4, 32)))
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w = rgb.shape[:2]
    coords: list[tuple[int, int, int, int]] = []
    tiles: list[np.ndarray] = []
    for y in _tile_starts(h, tile_size, tile_stride):
        for x in _tile_starts(w, tile_size, tile_stride):
            crop, ch, cw = _extract_rgb_tile(rgb, x, y, tile_size)
            coords.append((x, y, ch, cw))
            tiles.append(crop.transpose(2, 0, 1))

    win = _blend_window(tile_size)
    accum = np.zeros((h, w), dtype=np.float64)
    weights = np.zeros((h, w), dtype=np.float64)
    batch_size = 16
    for start in range(0, len(tiles), batch_size):
        batch = torch.from_numpy(np.stack(tiles[start:start + batch_size])).to(device)
        probs = torch.sigmoid(model(batch))[:, 0].float().cpu().numpy()
        for prob, (x, y, ch, cw) in zip(probs, coords[start:start + batch_size]):
            w_patch = win[:ch, :cw]
            accum[y:y + ch, x:x + cw] += prob[:ch, :cw] * w_patch
            weights[y:y + ch, x:x + cw] += w_patch
    return (accum / np.maximum(weights, 1e-8)).astype(np.float32)


@lru_cache(maxsize=2)
def _medsam_model(checkpoint_path: str, device_name: str, model_type: str):
    try:
        from segment_anything import sam_model_registry
    except ImportError as exc:
        raise RuntimeError("MedSAM requires segment-anything. Install with: pip install -e '.[sam]'") from exc
    sam = sam_model_registry[model_type]()
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    sam.load_state_dict(state, strict=True)
    sam.to(device=torch.device(device_name))
    sam.eval()
    return sam


def medsam_probability(
    image: Image.Image,
    checkpoint: Path,
    box_xyxy: tuple[int, int, int, int],
    device: torch.device,
    model_type: str = "vit_b",
) -> np.ndarray:
    """Run the official MedSAM ViT-B inference preprocessing and box decoder."""
    from skimage.transform import resize

    model = _medsam_model(str(checkpoint.resolve()), str(device), model_type)
    image_rgb = np.asarray(image.convert("RGB"))
    height, width = image_rgb.shape[:2]
    resized = resize(
        image_rgb, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True
    ).astype(np.uint8)
    resized = resized.astype(np.float32)
    low, high = float(resized.min()), float(resized.max())
    normalized = (resized - low) / max(high - low, 1e-8)
    tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
    x0, y0, x1, y1 = box_xyxy
    box = np.asarray([[[x0 / width * 1024, y0 / height * 1024,
                        x1 / width * 1024, y1 / height * 1024]]], dtype=np.float32)
    box_tensor = torch.from_numpy(box).to(device)
    with torch.inference_mode():
        embedding = model.image_encoder(tensor)
        sparse, dense = model.prompt_encoder(points=None, boxes=box_tensor, masks=None)
        logits, _ = model.mask_decoder(
            image_embeddings=embedding,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        probabilities = torch.nn.functional.interpolate(
            torch.sigmoid(logits), size=(height, width), mode="bilinear", align_corners=False
        )
    return probabilities[0, 0].float().cpu().numpy()


def target_box(mask: np.ndarray, margin: int = 5) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(np.asarray(mask) > 0)
    if len(xs) == 0:
        return None
    h, w = mask.shape
    return (
        max(0, int(xs.min()) - margin),
        max(0, int(ys.min()) - margin),
        min(w - 1, int(xs.max()) + margin),
        min(h - 1, int(ys.max()) + margin),
    )
