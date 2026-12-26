from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

METRIC_SPECS: dict[str, dict[str, str]] = {
    "dice": {
        "label": "Dice (%)",
        "direction": "↑",
        "formula": r"\mathrm{Dice} = \frac{2\,\mathrm{TP}}{2\,\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}",
        "path": "预测区域与真实区域的整体空间重叠度；预测与真值均为空掩膜时记 1.0。",
    },
    "iou": {
        "label": "IoU (%)",
        "direction": "↑",
        "formula": r"\mathrm{IoU} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}",
        "path": "预测前景集合与真实前景集合的交并比，对微小偏差惩罚严于 Dice；双侧均空时记 1.0。",
    },
    "precision": {
        "label": "Precision (%)",
        "direction": "↑",
        "formula": r"\mathrm{Precision} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}}",
        "path": "预测前景中的真实目标比例（查准率），反映抑制超声声影与背景散斑误报（FP）的能力。",
    },
    "recall": {
        "label": "Recall (%)",
        "direction": "↑",
        "formula": r"\mathrm{Recall} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}}",
        "path": "真实微小结构被成功检出的比例（查全率），反映捕捉 1~2 px 末梢细支与极微病灶（抗 FN）的能力。",
    },
    "hd95": {
        "label": "HD95 (px)",
        "direction": "↓",
        "formula": r"d(p,g)=\sqrt{(x_1-x_2)^2+(y_1-y_2)^2},\quad \mathrm{HD}_{95}=\mathrm{P}_{95}\!\left(d(S_P,S_G)\cup d(S_G,S_P)\right)",
        "path": "预测轮廓与真实轮廓双向最近欧氏距离的第 95 百分位数（256×256 评估网格像素）；双空记 0.0，单侧为空记 NaN。",
    },
}


def binary_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
) -> dict[str, float]:
    """Compute the 5 standard binary segmentation metrics: Dice, IoU, Precision, Recall, and HD95."""
    pred = np.asarray(prediction, dtype=bool)
    truth = np.asarray(target, dtype=bool)
    if pred.shape != truth.shape:
        raise ValueError(f"Shape mismatch: prediction {pred.shape}, target {truth.shape}")
    tp = int(np.logical_and(pred, truth).sum())
    fp = int(np.logical_and(pred, ~truth).sum())
    fn = int(np.logical_and(~pred, truth).sum())
    dice = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 1.0
    iou = (tp / (tp + fp + fn)) if (tp + fp + fn) else 1.0
    precision = tp / (tp + fp) if tp + fp else (1.0 if not truth.any() else 0.0)
    recall = tp / (tp + fn) if tp + fn else (1.0 if not pred.any() else 0.0)
    if not pred.any() and not truth.any():
        hd95 = 0.0
    elif not pred.any() or not truth.any():
        hd95 = float("nan")
    else:
        pred_surface = pred ^ binary_erosion(pred)
        true_surface = truth ^ binary_erosion(truth)
        d_true = distance_transform_edt(~true_surface)[pred_surface]
        d_pred = distance_transform_edt(~pred_surface)[true_surface]
        hd95 = float(np.percentile(np.concatenate([d_true, d_pred]), 95))
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "hd95": hd95,
    }


def error_overlay(
    image_rgb: np.ndarray,
    prediction: np.ndarray,
    target: np.ndarray,
    roi: np.ndarray | None = None,
    alpha: float = 0.78,
    neutral_bg: bool = False,
) -> np.ndarray:
    """Render pixel-level TP (Green), FP (Red), FN (Blue) diagnostic overlay.

    When `neutral_bg=True` (recommended for orange-red retinal fundus or pink/purple H&E slides),
    the underlying tissue is converted to neutral grayscale so red FP pixels never blend into
    warm-colored backgrounds.
    """
    rgb = np.asarray(image_rgb, dtype=np.uint8)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    pred = np.asarray(prediction, dtype=bool)
    truth = np.asarray(target, dtype=bool)
    if roi is not None:
        valid = np.asarray(roi, dtype=bool)
        pred = pred & valid
        truth = truth & valid

    if neutral_bg:
        lum = np.dot(rgb.astype(np.float32), [0.299, 0.587, 0.114]) * 0.72 + 18.0
        canvas = np.stack([lum, lum, lum], axis=-1)
    else:
        canvas = rgb.astype(np.float32).copy()

    tp_mask = pred & truth
    fp_mask = pred & ~truth
    fn_mask = ~pred & truth

    colors = (
        (tp_mask, np.array([34.0, 205.0, 98.0], dtype=np.float32)),    # Vivid Green: TP
        (fp_mask, np.array([239.0, 68.0, 68.0], dtype=np.float32)),    # Vivid Red: FP
        (fn_mask, np.array([59.0, 130.0, 246.0], dtype=np.float32)),   # Vivid Blue: FN
    )
    for mask, color in colors:
        if mask.any():
            canvas[mask] = (1.0 - alpha) * canvas[mask] + alpha * color
    if roi is not None:
        outside = ~np.asarray(roi, dtype=bool)
        canvas[outside] *= 0.32
    return np.clip(canvas, 0, 255).astype(np.uint8)
