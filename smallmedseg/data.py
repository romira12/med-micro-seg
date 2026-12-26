from __future__ import annotations

import csv
import hashlib
import random
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def to_project_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def resolve_manifest_path(raw_value: str, manifest_path: Path | None = None) -> str:
    if not raw_value:
        return ""
    candidate = Path(raw_value)
    if candidate.is_absolute():
        if candidate.exists():
            return str(candidate)
        normalized = raw_value.replace("\\", "/")
        if "data/raw/" in normalized:
            rel_tail = "data/raw/" + normalized.split("data/raw/", 1)[1]
            repaired = PROJECT_ROOT / rel_tail
            if repaired.exists():
                return str(repaired.resolve())
        return str(candidate)
    proj_candidate = PROJECT_ROOT / candidate
    if proj_candidate.exists():
        return str(proj_candidate.resolve())
    if manifest_path is not None:
        local_candidate = manifest_path.parent / candidate
        if local_candidate.exists():
            return str(local_candidate.resolve())
    return raw_value


def _key(path: Path) -> str:
    value = path.stem.casefold().replace("_mask", "").replace("-mask", "")
    value = re.sub(r"[_-]manual\d+$", "", value)
    value = re.sub(r"_(training|test)$", "", value)
    return value


def discover_pairs(image_dir: Path, mask_dir: Path) -> list[tuple[Path, Path]]:
    """Match image/mask files by stem; masks may use a `_mask` suffix."""
    mask_files = [p for p in mask_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    masks: dict[str, Path] = {}
    duplicate_keys: dict[str, list[str]] = {}
    for mask in mask_files:
        key = _key(mask)
        if key in masks:
            duplicate_keys.setdefault(key, [masks[key].name]).append(mask.name)
        masks[key] = mask
    if duplicate_keys:
        detail = "; ".join(f"{key}: {names}" for key, names in duplicate_keys.items())
        raise ValueError(f"Several masks match the same image key; select one annotation per case: {detail}")
    image_files = sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    pairs = []
    unmatched = []
    for image in image_files:
        mask = masks.get(_key(image))
        if mask is not None:
            pairs.append((image, mask))
        else:
            unmatched.append(image.name)
    if not pairs or unmatched:
        detail = f"; unmatched images (first 5): {unmatched[:5]}" if unmatched else ""
        if not pairs:
            detail += "; no matching pairs found"
        raise ValueError(f"Image/mask pairing needs review under {image_dir} and {mask_dir}{detail}")
    paired_masks = {mask.resolve() for _, mask in pairs}
    orphan_masks = [p.name for p in mask_files if p.resolve() not in paired_masks]
    if orphan_masks:
        raise ValueError(f"Unmatched mask files (first 5): {orphan_masks[:5]}")
    if len(pairs) != len(image_files):
        raise ValueError(f"No image/mask pairs found under {image_dir} and {mask_dir}")
    return pairs


def inspect_pairs(pairs: list[tuple[Path, Path]]) -> list[str]:
    """Return annotation warnings for human review before training."""
    warnings = []
    for image_path, mask_path in pairs:
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            if image.size != mask.size:
                warnings.append(f"size differs: {image_path.name} {image.size} vs {mask_path.name} {mask.size}; loader will resize the mask with nearest-neighbor")
            values = np.asarray(mask.convert("L"))
            foreground = float((values > 0).mean())
            if foreground == 0:
                warnings.append(f"empty annotation: {mask_path.name}")
            elif foreground >= 0.5:
                warnings.append(f"foreground occupies {foreground:.1%} of {mask_path.name}; verify label polarity and conversion")
    return warnings


def _case_id(stem: str) -> str:
    value = stem.casefold().replace("_mask", "").replace("-mask", "")
    if re.match(r"^tcga-[a-z0-9]{2}-[a-z0-9]{4}(?:-|$)", value):
        return "-".join(value.split("-")[:3])
    return value


def split_pairs(
    pairs: Iterable[tuple[Path, Path]], seed: int = 42,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> list[dict[str, str]]:
    """Deterministic case-level split. All files from one case share a split."""
    if len(ratios) != 3 or any(r < 0 for r in ratios) or not np.isclose(sum(ratios), 1.0):
        raise ValueError("ratios must be three non-negative values that sum to 1")
    grouped: dict[str, list[tuple[Path, Path]]] = {}
    for image, mask in pairs:
        grouped.setdefault(_case_id(image.stem), []).append((image, mask))
    case_ids = sorted(grouped)
    case_ids.sort(key=lambda x: hashlib.sha256(f"{seed}:{x}".encode()).hexdigest())
    n = len(case_ids)
    if n < 3:
        raise ValueError("At least three distinct cases are required for train/val/test splitting")
    n_train = max(1, int(round(n * ratios[0])))
    n_val = max(1, int(round(n * ratios[1])))
    if n_train + n_val >= n:
        n_train, n_val = n - 2, 1
    assignment = {case: "train" for case in case_ids[:n_train]}
    assignment.update({case: "val" for case in case_ids[n_train:n_train + n_val]})
    assignment.update({case: "test" for case in case_ids[n_train + n_val:]})
    rows = []
    for case, files in grouped.items():
        for image, mask in files:
            rows.append({"image": to_project_relative(image), "mask": to_project_relative(mask), "case_id": case, "split": assignment[case]})
    return sorted(rows, key=lambda row: (row["split"], row["case_id"], row["image"]))


def write_manifest(rows: list[dict[str, str]], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "mask", "case_id", "split"])
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(path: Path, split: str | None = None) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    required = {"image", "mask", "case_id", "split"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest must contain columns: {', '.join(sorted(required))}")
    case_splits: dict[str, str] = {}
    image_splits: dict[str, str] = {}
    for row in rows:
        if row['split'] not in {'train', 'val', 'test'} or not row['case_id']:
            raise ValueError('Invalid split or empty case_id in manifest')
        row['image'] = resolve_manifest_path(row['image'], path)
        row['mask'] = resolve_manifest_path(row['mask'], path)
        if row.get('roi'):
            row['roi'] = resolve_manifest_path(row['roi'], path)
        for key, assignments in ((row['case_id'], case_splits),
                                 (str(Path(row['image']).resolve()), image_splits)):
            if key in assignments and assignments[key] != row['split']:
                raise ValueError(f'Data leakage across splits: {key}')
            assignments[key] = row['split']
    if split is not None:
        rows = [row for row in rows if row["split"] == split]
    if not rows:
        raise ValueError(f"No records found for split '{split}'")
    return rows


class SegmentationDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], image_size: int = 256, augment: bool = False):
        self.rows, self.image_size, self.augment = rows, image_size, augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.rows[index]
        image = Image.open(row["image"]).convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        mask = Image.open(row["mask"]).convert("L").resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        mask_array = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32)
        if self.augment and random.random() < 0.5:
            image_array, mask_array = image_array[:, ::-1].copy(), mask_array[:, ::-1].copy()
        if self.augment and random.random() < 0.5:
            image_array, mask_array = image_array[::-1].copy(), mask_array[::-1].copy()
        return {
            "image": torch.from_numpy(image_array.transpose(2, 0, 1)),
            "mask": torch.from_numpy(mask_array[None]),
            "case_id": row["case_id"],
            "image_path": row["image"],
        }
