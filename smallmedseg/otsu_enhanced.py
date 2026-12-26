"""Task-specific, image-only Otsu baselines. No lesion masks or prompts at inference.

Parameters are selected on validation data by tools/refine_otsu.py and frozen in
configs/otsu_<dataset>.json. All spatial parameters refer to a 256x256 image.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import color, exposure, filters, morphology

ROOT = Path(__file__).resolve().parents[1]
SIZE = 256


def largest_component(mask: np.ndarray) -> np.ndarray:
    labels, n = ndi.label(mask)
    if not n:
        return np.zeros_like(mask, dtype=bool)
    counts = np.bincount(labels.ravel()); counts[0] = 0
    return labels == counts.argmax()


def estimate_fov(rgb: np.ndarray) -> np.ndarray:
    """Detect illuminated retina from image pixels, not vessel annotations."""
    mask = np.max(rgb, axis=2) > 0.08
    mask = ndi.binary_fill_holes(largest_component(mask))
    return ndi.binary_erosion(mask, iterations=2, border_value=0)


def normalize(values: np.ndarray, roi: np.ndarray) -> np.ndarray:
    if not roi.any():
        return np.zeros_like(values, dtype=np.float32)
    lo, hi = np.percentile(values[roi], [1, 99])
    return np.clip((values - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)


def prepare_image(image: Image.Image, dataset: str, config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = np.asarray(image.convert('RGB').resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    gray = color.rgb2gray(rgb)
    roi = np.ones(gray.shape, dtype=bool)
    if dataset == 'monuseg':
        if config['feature'] == 'hematoxylin':
            signal = color.rgb2hed(np.maximum(rgb, 1 / 255))[..., 0]
        elif config['feature'] == 'blue_excess':
            signal = rgb[..., 2] - (rgb[..., 0] + rgb[..., 1]) / 2
        else:
            signal = 1 - gray
        signal = ndi.gaussian_filter(signal, config['sigma'])
        return signal, roi, gray
    if dataset == 'drive':
        roi = estimate_fov(rgb)
        if not roi.any():
            return np.zeros_like(gray), roi, gray
        green = normalize(rgb[..., 1], roi)
        # Nearest-interior extension prevents artificial ridges at the black rim.
        indices = ndi.distance_transform_edt(~roi, return_distances=False, return_indices=True)
        green = green[tuple(indices)]
        green = exposure.equalize_adapthist(green, kernel_size=32, clip_limit=config['clip'])
        if config['feature'] == 'black_tophat':
            signal = morphology.black_tophat(green, morphology.disk(config['radius']))
        else:
            signal = filters.sato(green, sigmas=(0.7, 1.2, 2.0), black_ridges=True)
        signal[~roi] = 0
        return signal, roi, gray
    if dataset == 'busi':
        margin = int(SIZE * config['margin'])
        roi[:] = False
        roi[margin:SIZE-margin, margin:SIZE-margin] = True
        gray = ndi.gaussian_filter(ndi.median_filter(gray, size=5), 1)
        gray = normalize(gray, roi)
        if config['feature'] == 'local_dark':
            signal = np.maximum(ndi.gaussian_filter(gray, 15) - gray, 0)
        else:
            signal = 1 - gray
        return signal, roi, gray
    raise ValueError(f'Unsupported Otsu dataset: {dataset}')


def finish_mask(signal: np.ndarray, roi: np.ndarray, gray: np.ndarray, dataset: str, config: dict) -> np.ndarray:
    if not roi.any() or np.ptp(signal[roi]) < 1e-6:
        return np.zeros_like(roi)
    threshold = float(filters.threshold_otsu(signal[roi]))
    if dataset == 'busi' and config['feature'] == 'global_dark':
        # Multiplying the brightness cutoff is different from scaling darkness.
        cutoff = (1 - threshold) * config['factor']
        mask = (gray < cutoff) & roi
    else:
        mask = (signal > threshold * config['factor']) & roi
    if dataset != 'busi':
        mask = morphology.remove_small_objects(mask, min_size=config['min_size'])
        if dataset == 'monuseg':
            mask = morphology.remove_small_holes(mask, area_threshold=6)
        return mask & roi
    mask = ndi.binary_opening(mask, structure=morphology.disk(2))
    mask = ndi.binary_closing(mask, structure=morphology.disk(3))
    mask = ndi.binary_fill_holes(mask) & roi
    labels, n = ndi.label(mask)
    best = np.zeros_like(mask); best_score = -np.inf
    h, w = gray.shape
    roi_edge = roi & ~ndi.binary_erosion(roi)
    for i, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        component = labels == i
        area = component.sum()
        if area < h*w*0.004 or area > h*w*0.45:
            continue
        # Reject frame/shadow regions connected to the chosen search boundary.
        if np.any(component & roi_edge):
            continue
        ring = ndi.binary_dilation(component, structure=morphology.disk(5)) & ~component & roi
        if not ring.any():
            continue
        contrast = float(gray[ring].mean() - gray[component].mean())
        if contrast < config['min_contrast']:
            continue
        y, x = ndi.center_of_mass(component)
        centrality = np.exp(-((x/w-0.5)**2+(y/h-0.5)**2)/0.18)
        score = np.sqrt(area) * max(contrast, 0) * centrality
        if score > best_score:
            best, best_score = component, score
    return best


def load_config(dataset: str, path: Path | None = None) -> dict:
    path = path or ROOT / 'configs' / f'otsu_{dataset}.json'
    doc = json.loads(path.read_text(encoding='utf-8'))
    if doc['dataset'] != dataset or doc['image_size'] != SIZE:
        raise ValueError('Otsu configuration dataset/resolution mismatch')
    return doc['parameters']


def enhanced_otsu(image: Image.Image, dataset: str, config: dict | None = None) -> np.ndarray:
    """Return a boolean mask at the frozen 256x256 inference resolution."""
    config = load_config(dataset) if config is None else config
    return finish_mask(*prepare_image(image, dataset, config), dataset, config)


def enhanced_otsu_probability(image: Image.Image, dataset: str) -> np.ndarray:
    """UI output restored to native size using nearest-neighbor interpolation."""
    mask = enhanced_otsu(image, dataset)
    return np.asarray(Image.fromarray(mask.astype(np.uint8)).resize(image.size, Image.Resampling.NEAREST), dtype=np.float32)
