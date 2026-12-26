from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw

from smallmedseg.data import PROJECT_ROOT, read_manifest
from smallmedseg.inference import (
    load_torch_model,
    medsam_probability,
    otsu_probability,
    target_box,
    torch_probability,
)
from smallmedseg.medsam_finetune import medsam_tiled_probability
from smallmedseg.metrics import METRIC_SPECS, binary_metrics, error_overlay
from smallmedseg.otsu_enhanced import enhanced_otsu, enhanced_otsu_probability
from smallmedseg.upload_matching import matching_cases

CURATED_FAIL_STEMS = {
    "TCGA-HT-8564-01Z-00-DX1",
    "TCGA-EJ-A46H-01A-03-TSC",
    "TCGA-AC-A2FO-01A-01-TS1",
    "drive_23",
    "Image_10L",
    "Image_13R",
    "benign_248",
    "benign_108",
    "malignant_181",
    "malignant_158",
    "normal_94",
    "normal_32",
}

MODEL_SPECS = {
    "otsu_enhanced": {
        "name": "改进版 Otsu",
        "category": "传统阈值分割（针对性预处理改进）",
        "params": "免训练（0 参数）",
        "adapt": {
            "monuseg": "分离 H&E 病理切片细胞核染色通道 + 高斯平滑 + 面积滤波（验证集 27 组网格选参锁定）",
            "drive": "提取眼底绿通道 + 局部对比度增强 (CLAHE) + 圆形底帽变换提取暗血管（验证集 24 组网格选参锁定）",
            "busi": "中值与高斯联合去噪 + 局部暗区对比度加权 + 主连通域筛选（验证集 36 组网格选参锁定）",
        },
        "train_cfg": {"monuseg": "免训练 ｜ 固定阈值 0.50", "drive": "免训练 ｜ 固定阈值 0.50", "busi": "免训练 ｜ 固定阈值 0.50"},
    },
    "otsu_raw": {
        "name": "原始灰度 Otsu",
        "category": "传统全局阈值分割基线",
        "params": "免训练（0 参数）",
        "adapt": {
            "monuseg": "直接对 RGB 转灰度图像计算直方图最大类间方差阈值（未分离染色通道）",
            "drive": "直接对整幅眼底灰度图计算全局最大类间方差阈值（易受黑色视野边框与光照不均干扰）",
            "busi": "直接对超声灰度图计算全局最大类间方差阈值（易受大面积散斑与声影干扰）",
        },
        "train_cfg": {"monuseg": "免训练 ｜ 固定阈值 0.50", "drive": "免训练 ｜ 固定阈值 0.50", "busi": "免训练 ｜ 固定阈值 0.50"},
    },
    "unet": {
        "name": "U-Net (base=48)",
        "category": "卷积神经网络 (CNN 编码—解码架构)",
        "params": "17.46M 可训练参数",
        "adapt": {
            "monuseg": "将基础卷积通道由 32 拓宽至 48，配合 256×256 原生切块与 65% 前景采样保留密集细胞核边缘",
            "drive": "拓宽浅层卷积通道至 48，结合 256×256 原生切块与正弦平滑窗拼接保留 1~2 px 末梢微血管",
            "busi": "4 级对称卷积跳跃连接提取局部边缘，256×256 整图输入结合 BCE+Dice 联合损失训练",
        },
        "train_cfg": {
            "monuseg": "lr = 8e-4 ｜ 最优轮次 Ep* = 34 ｜ 锁定阈值 τ* = 0.50",
            "drive": "lr = 8e-4 ｜ 最优轮次 Ep* = 35 ｜ 锁定阈值 τ* = 0.65",
            "busi": "lr = 8e-4 ｜ 最优轮次 Ep* = 36 ｜ 锁定阈值 τ* = 0.30",
        },
    },
    "swin_unet": {
        "name": "Swin-Unet",
        "category": "纯 Transformer 分割网络（零卷积层）",
        "params": "34.28M 可训练参数",
        "adapt": {
            "monuseg": "将 Swin-T 预训练权重迁移至纯线性块嵌入层，相对位置偏置 7×7→8×8 双三次插值，移位窗口建模核间对比度",
            "drive": "零卷积纯自注意力移位窗口建模长程管状血管连续性，256×256 原生切块正弦平滑窗拼接",
            "busi": "纯窗口自注意力编码—解码结构，256×256 整图输入建模超声全局组织上下文",
        },
        "train_cfg": {
            "monuseg": "lr = 3e-4 ｜ 最优轮次 Ep* = 25 ｜ 锁定阈值 τ* = 0.50",
            "drive": "lr = 3e-4 ｜ 最优轮次 Ep* = 12 ｜ 锁定阈值 τ* = 0.50",
            "busi": "lr = 3e-4 ｜ 最优轮次 Ep* = 40 ｜ 锁定阈值 τ* = 0.65",
        },
    },
    "transunet": {
        "name": "轻量化 TransUNet",
        "category": "CNN + Transformer 混合分割网络",
        "params": "10.71M 可训练参数",
        "adapt": {
            "monuseg": "ResNet-34 前三层提取局部核边缘 + 瓶颈层 2 层 8 头自注意力 + 原图分辨率浅层跳跃连接",
            "drive": "ResNet-34 局部纹理特征 + 全局自注意力抑制背景伪影 + 原图分辨率跳跃连接保护微血管宽度",
            "busi": "局部卷积细节与全局自注意力结合抑制超声下方深色声影，参数量较原版压缩约 90%，抗少样本过拟合",
        },
        "train_cfg": {
            "monuseg": "lr = 4e-4 ｜ 最优轮次 Ep* = 13 ｜ 锁定阈值 τ* = 0.40",
            "drive": "lr = 4e-4 ｜ 最优轮次 Ep* = 13 ｜ 锁定阈值 τ* = 0.70",
            "busi": "lr = 4e-4 ｜ 最优轮次 Ep* = 42 ｜ 锁定阈值 τ* = 0.65",
        },
    },
    "medsam_ft": {
        "name": "MedSAM-FT（无提示微调）",
        "category": "医学视觉大模型参数高效微调（全自动 · 零人工提示）",
        "params": "总参 93.74M（冻结编码器，仅训练 4.06M / 4.3% 掩膜解码器）",
        "adapt": {
            "monuseg": "冻结 MedSAM ViT-B 图像编码器，在 256×256 切块上固定外框微调轻量解码器实现全自动细胞核分割",
            "drive": "冻结图像编码器，在 256×256 切块上固定外框微调 4.3% 解码器参数适配微细血管无提示推理",
            "busi": "冻结图像编码器，传入固定整图外框 [0,0,W,H] 微调掩膜解码器，实现无人工画框的全自动超声分割",
        },
        "train_cfg": {
            "monuseg": "lr = 1e-4 ｜ 最优轮次 Ep* = 18 ｜ 锁定阈值 τ* = 0.40",
            "drive": "lr = 1.5e-4 ｜ 最优轮次 Ep* = 30 ｜ 锁定阈值 τ* = 0.50",
            "busi": "lr = 1e-4 ｜ 最优轮次 Ep* = 21 ｜ 锁定阈值 τ* = 0.40",
        },
    },
    "medsam_box": {
        "name": "MedSAM（框提示交互参照*）",
        "category": "提示驱动医学分割大模型（需人工交互画框参照）",
        "params": "93.74M 冻结预训练参数",
        "adapt": {
            "monuseg": "保持官方 MedSAM 权重不变，输入前景目标外接矩形框（密集多核场景下全图单框覆盖整图，仅作交互参照）",
            "drive": "保持官方 MedSAM 权重不变，输入血管网外接矩形框（全视野网状结构无法靠单框分离背景，仅作交互参照）",
            "busi": "保持官方 MedSAM 权重不变，模拟医生在超声图像上给出病灶外接矩形框定位提示，排除框外声影与文字伪影",
        },
        "train_cfg": {
            "monuseg": "官方冻结权重 ｜ 交互式外接框提示 ｜ 阈值 0.50",
            "drive": "官方冻结权重 ｜ 交互式外接框提示 ｜ 阈值 0.50",
            "busi": "官方冻结权重 ｜ 交互式外接框提示 ｜ 阈值 0.50",
        },
    },
}

st.set_page_config(page_title="微小结构医学图像分割系统", layout="wide")
st.markdown(
    """
<style>
html { font-size: 16px; }
[data-testid="stMainBlockContainer"] {
    max-width: 1720px;
    padding: 1.2rem 2.0rem 2.4rem;
}
.header-meta {
    background: #f1f5f9; color: #1e3a8a; border-left: 4px solid #1e3a8a;
    padding: 0.45rem 0.9rem; font-size: 0.92rem; font-weight: 600; margin-bottom: 0.75rem;
}
.model-spec-box {
    background: #f8fafc; border: 1px solid #cbd5e1; border-left: 4px solid #0f766e;
    padding: 0.6rem 0.95rem; font-size: 0.88rem; margin: 0.35rem 0 0.65rem; line-height: 1.55;
}
.legend-box {
    background: #f8fafc; border: 1px solid #cbd5e1;
    padding: 0.5rem 0.9rem; font-size: 0.88rem; margin: 0.35rem 0 0.75rem;
}
.dot-tp { color: #16a34a; font-weight: 700; }
.dot-fp { color: #dc2626; font-weight: 700; }
.dot-fn { color: #2563eb; font-weight: 700; }
.dot-pred { color: #d97706; font-weight: 700; }
</style>
""",
    unsafe_allow_html=True,
)

st.title("微小结构医学图像分割系统")
st.markdown(
    '<div class="header-meta">'
    "三组公开医学影像数据集（病理细胞核 / 眼底微细血管 / 乳腺超声病灶） ｜ "
    "5 类共 7 种分割算法 ｜ "
    "5 项标准定量评价指标（Dice / IoU / Precision / Recall / HD95）"
    "</div>",
    unsafe_allow_html=True,
)

DATASETS = {
    "第一组：病理细胞核 (MoNuSeg)": (
        "monuseg",
        "monuseg",
        "MoNuSeg 公开集（51 例多器官 H&E 切片：31 训练 / 6 验证 / 14 跨器官测试，256×256 原生切块输入）。",
    ),
    "第二组(本院)：眼底血管 (DRIVE)": (
        "drive",
        "drive",
        "DRIVE 眼底血管公开集（20 例：14 训练 / 3 验证 / 3 本院测试，限定圆形有效视野 FOV 内评测）。",
    ),
    "第二组(跨院)：眼底血管 (CHASE_DB1)": (
        "chase_db1",
        "drive",
        "CHASE_DB1 跨院眼底公开集（28 例全部未参与训练，直接调用 14 例 DRIVE 训练权重执行跨院零样本测试）。",
    ),
    "第三组：乳腺超声病灶 (BUSI)": (
        "busi",
        "busi",
        "BUSI 乳腺超声公开集（780 例：546 训练 / 117 验证 / 117 测试，含 28 例 <3% 极微病灶与 20 例正常无病灶对照）。",
    ),
}

SINGLE_METHODS = [
    "改进版 Otsu（分模态预处理阈值）",
    "原始灰度 Otsu（传统全局阈值基线）",
    "U-Net（卷积编码—解码网络，base=48）",
    "Swin-Unet（零卷积纯 Transformer）",
    "轻量化 TransUNet（ResNet-34 + 自注意力 + 原分辨率跳跃）",
    "MedSAM-FT（无提示微调：仅训练 4.3% 解码器）",
    "MedSAM（框提示交互参照*）",
]

AUTO_COMPARE_METHODS = [
    ("otsu_enhanced", "改进版 Otsu"),
    ("unet", "U-Net"),
    ("swin_unet", "Swin-Unet"),
    ("transunet", "轻量化 TransUNet"),
    ("medsam_ft", "MedSAM-FT (无提示)"),
]

METRIC_ORDER = ["dice", "iou", "precision", "recall", "hd95"]

METHOD_LABELS_BENCH = {
    "otsu_raw": "原始灰度 Otsu",
    "otsu_enhanced": "改进版 Otsu",
    "unet": "U-Net (base=48)",
    "swin_unet": "Swin-Unet",
    "transunet": "轻量化 TransUNet",
    "medsam_ft": "MedSAM-FT (无提示微调)",
    "medsam_box": "MedSAM (框提示交互参照)*",
}


def _resolve_manifest(ds_name: str) -> Path | None:
    full_mp = PROJECT_ROOT / f"data/processed/{ds_name}/manifest.csv"
    if full_mp.is_file():
        return full_mp
    sample_mp = PROJECT_ROOT / f"sample_data/{ds_name}/manifest.csv"
    if sample_mp.is_file():
        return sample_mp
    return None


def _match_across_datasets(image_bytes: bytes, image_name: str, active_ds: str) -> tuple[str | None, dict[str, str] | None]:
    search_order = [active_ds] + [d for d in ("monuseg", "drive", "chase_db1", "busi") if d != active_ds]
    for ds_key in search_order:
        mp = _resolve_manifest(ds_key)
        if mp is None:
            continue
        hits = matching_cases(image_bytes, mp)
        if len(hits) == 1:
            return ds_key, hits[0]
    # Fallback: exact filename stem match across manifests
    stem = Path(image_name).stem.lower()
    for ds_key in search_order:
        mp = _resolve_manifest(ds_key)
        if mp is None:
            continue
        for row in read_manifest(mp):
            if Path(row["image"]).stem.lower() == stem and Path(row["mask"]).is_file():
                return ds_key, row
    return None, None


def _make_color_overlay(rgb: np.ndarray, mask: np.ndarray, color=(245, 158, 11)) -> np.ndarray:
    out = rgb.copy()
    m = np.asarray(mask, dtype=bool)
    if m.any():
        c = np.array(color, dtype=np.float32)
        out[m] = np.clip(0.36 * out[m].astype(np.float32) + 0.64 * c, 0, 255).astype(np.uint8)
    return out


def _draw_box_preview(rgb: np.ndarray, box_xyxy: tuple[int, int, int, int]) -> np.ndarray:
    pil = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(pil)
    lw = max(2, min(pil.size) // 160)
    draw.rectangle(box_xyxy, outline=(250, 204, 21), width=lw)
    return np.asarray(pil)


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    if arr.dtype == bool:
        Image.fromarray(arr.astype(np.uint8) * 255).save(buf, format="PNG")
    else:
        Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@st.cache_resource(show_spinner=False)
def _cached_torch_model(model_key: str, ckpt_path: str, mtime_ns: int, device_str: str):
    return load_torch_model(model_key, Path(ckpt_path), torch.device(device_str))


def _run_method(
    method_key: str,
    image: Image.Image,
    model_dataset: str,
    device: torch.device,
    custom_threshold: float | None = None,
    box_xyxy: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, str]:
    """Return (native_mask_bool, eval256_mask_bool, used_threshold, protocol_note)."""
    w, h = image.size
    if method_key == "otsu_raw":
        prob_256 = otsu_probability(image.resize((256, 256), Image.Resampling.BILINEAR))
        mask_256 = prob_256 >= 0.5
        mask_nat = np.asarray(Image.fromarray(mask_256.astype(np.uint8) * 255).resize((w, h), Image.Resampling.NEAREST)) > 0
        return mask_nat, mask_256, 0.50, "原始灰度最大类间方差阈值"

    if method_key == "otsu_enhanced":
        mask_256 = enhanced_otsu(image, model_dataset)
        mask_nat = enhanced_otsu_probability(image, model_dataset) >= 0.5
        return mask_nat, mask_256, 0.50, "分模态预处理改进版 Otsu（验证集网格选参锁定）"

    if method_key in {"unet", "swin_unet", "transunet"}:
        ckpt = PROJECT_ROOT / f"checkpoints/{model_dataset}_{method_key}.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"未找到模型权重文件：{ckpt}（请将训练权重置于 checkpoints/ 目录）")
        model = _cached_torch_model(method_key, str(ckpt), ckpt.stat().st_mtime_ns, str(device))
        meta = getattr(model, "_checkpoint_meta", {})
        th = float(meta.get("threshold", 0.50)) if custom_threshold is None else float(custom_threshold)
        img_sz = int(meta.get("image_size", 256))
        prob = torch_probability(model, image, img_sz, device)
        if prob.shape != (256, 256):
            prob_256 = np.asarray(
                Image.fromarray(prob.astype(np.float32), mode="F").resize((256, 256), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            prob_nat = prob if prob.shape == (h, w) else np.asarray(
                Image.fromarray(prob.astype(np.float32), mode="F").resize((w, h), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            mode_str = f"256×256 原生切块正弦平滑窗拼接（阈值 {th:.2f}）"
        else:
            prob_256 = prob
            prob_nat = np.asarray(
                Image.fromarray(prob.astype(np.float32), mode="F").resize((w, h), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            mode_str = f"256×256 整图张量推理（阈值 {th:.2f}）"
        return prob_nat >= th, prob_256 >= th, th, mode_str

    if method_key == "medsam_ft":
        ckpt = PROJECT_ROOT / f"outputs/medsam_finetuned/{model_dataset}/best.pth"
        if not ckpt.is_file():
            ckpt_alt = PROJECT_ROOT / f"checkpoints/{model_dataset}_medsam_ft.pth"
            ckpt = ckpt_alt if ckpt_alt.is_file() else ckpt
        if not ckpt.is_file():
            raise FileNotFoundError(f"未找到 MedSAM-FT 微调权重：{ckpt}")
        meta = torch.load(ckpt, map_location="cpu", weights_only=True)
        th = float(meta.get("threshold", 0.50)) if custom_threshold is None else float(custom_threshold)
        prob_nat = medsam_tiled_probability(image, ckpt, device)
        prob_256 = np.asarray(
            Image.fromarray(prob_nat.astype(np.float32), mode="F").resize((256, 256), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        is_full = bool(meta.get("full_image", False))
        note = f"MedSAM-FT 整图外框无提示推理（阈值 {th:.2f}）" if is_full else f"MedSAM-FT 256切块无提示推理（阈值 {th:.2f}）"
        return prob_nat >= th, prob_256 >= th, th, note

    if method_key == "medsam_box":
        ckpt = PROJECT_ROOT / "checkpoints/medsam_vit_b.pth"
        if not ckpt.is_file():
            raise FileNotFoundError(f"未找到 MedSAM 基础权重：{ckpt}")
        th = 0.50 if custom_threshold is None else float(custom_threshold)
        box = box_xyxy if box_xyxy is not None else (0, 0, w - 1, h - 1)
        prob_nat = medsam_probability(image, ckpt, box, device)
        prob_256 = np.asarray(
            Image.fromarray(prob_nat.astype(np.float32), mode="F").resize((256, 256), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        return prob_nat >= th, prob_256 >= th, th, f"交互式框提示 Box={box}（阈值 {th:.2f}）"

    raise ValueError(f"未知分割方法: {method_key}")


def _score_pair(
    pred_nat: np.ndarray,
    pred_256: np.ndarray,
    gt_pil: Image.Image,
    roi_pil: Image.Image | None,
    native_size: tuple[int, int],
) -> tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray | None, tuple[int, int, int]]:
    w, h = native_size
    gt_nat = np.asarray(gt_pil.convert("L").resize((w, h), Image.Resampling.NEAREST), dtype=np.uint8) > 0
    gt_256 = np.asarray(gt_pil.convert("L").resize((256, 256), Image.Resampling.NEAREST), dtype=np.uint8) > 0
    roi_nat = None
    if roi_pil is not None:
        roi_nat = np.asarray(roi_pil.convert("L").resize((w, h), Image.Resampling.NEAREST), dtype=np.uint8) > 0
        roi_256 = np.asarray(roi_pil.convert("L").resize((256, 256), Image.Resampling.NEAREST), dtype=np.uint8) > 0
        pred_nat = pred_nat & roi_nat
        gt_nat = gt_nat & roi_nat
        pred_256 = pred_256 & roi_256
        gt_256 = gt_256 & roi_256
    tp_c = int((pred_256 & gt_256).sum())
    fp_c = int((pred_256 & ~gt_256).sum())
    fn_c = int((~pred_256 & gt_256).sum())
    return binary_metrics(pred_256, gt_256), binary_metrics(pred_nat, gt_nat), gt_nat, roi_nat, (tp_c, fp_c, fn_c)


ds_choice = st.radio("选择分割任务（三组公开医学影像数据集）", list(DATASETS.keys()), horizontal=True)
active_dataset, model_dataset, ds_caption = DATASETS[ds_choice]
st.caption(ds_caption)

tab_infer, tab_bench = st.tabs([
    "1. 图像分割与多模型对比",
    "2. 测试集五项指标汇总表",
])

# ==================== TAB 1: INTERACTIVE SEGMENTATION ====================
with tab_infer:
    col_src, col_mode = st.columns([1.2, 1.2])
    with col_src:
        source = st.radio(
            "图像输入方式",
            ["内置测试集样本", "从本地数据集文件夹选择图像"],
            horizontal=True,
            key=f"src_{active_dataset}",
        )
    with col_mode:
        infer_mode = st.radio(
            "对比展示模式",
            ["单模型分割与误差诊断", "五类全自动方法同屏对比"],
            horizontal=True,
            key=f"mode_{active_dataset}",
        )

    manifest_path = _resolve_manifest(active_dataset)
    demo_mask_path: str | None = None
    demo_roi_path: str | None = None
    truth_origin = "测试集真实标注"
    split_tag = "测试集"
    image_bytes: bytes | None = None
    image_name = "sample.png"
    effective_ds = active_dataset
    effective_model_ds = model_dataset

    if source == "从本地数据集文件夹选择图像":
        up_col1, up_col2 = st.columns(2)
        with up_col1:
            uploaded = st.file_uploader(
                "选择医学图像文件 (支持从配套数据集训/验/测或失败样本 images 目录选图)",
                type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
                key=f"up_img_{active_dataset}",
            )
        if uploaded is None:
            st.info("请从配套数据集文件夹中选择一张图像文件，或切换至“内置测试集样本”。")
            st.stop()
        image_bytes, image_name = uploaded.getvalue(), uploaded.name
        matched_ds, m_row = _match_across_datasets(image_bytes, image_name, active_dataset)
        if matched_ds is not None and m_row is not None:
            effective_ds = matched_ds
            effective_model_ds = "drive" if matched_ds == "chase_db1" else matched_ds
            demo_mask_path = m_row["mask"]
            demo_roi_path = m_row.get("roi") or None
            split_tag = {"train": "训练集", "val": "验证集", "test": "测试集"}.get(m_row.get("split", ""), "本地集")
            truth_origin = f"自动关联数据集真实标注（{effective_ds.upper()} · {split_tag}）"
            st.success(f"已自动识别样本 `{Path(image_name).stem}`（所属任务：{effective_ds.upper()} · {split_tag}），自动加载真实标注掩膜。")
        else:
            split_tag = "外部输入图像"
            st.info("外部图像：可直接执行分割；若在右侧选入对应二值真值掩膜，将自动计算 5 项指标并生成红绿蓝误差诊断图。")
        with up_col2:
            gt_upload = st.file_uploader(
                "可选：选择对应二值真值掩膜 (masks 文件夹)",
                type=["png", "tif", "tiff", "bmp", "gif"],
                key=f"up_gt_{active_dataset}_{hashlib.sha256(image_bytes).hexdigest()[:12]}",
            )
    else:
        gt_upload = None
        if manifest_path is None:
            st.error("未找到内置数据清单文件。")
            st.stop()
        all_samples = read_manifest(manifest_path, "test")
        fail_samples = [r for r in all_samples if Path(r["image"]).stem in CURATED_FAIL_STEMS]

        f_col1, f_col2 = st.columns([1.0, 2.0])
        with f_col1:
            filter_options = ["全部测试样本"] + ([f"典型失败样本 ({len(fail_samples)}例)"] if fail_samples else [])
            sample_filter = st.selectbox("样本筛选", filter_options, key=f"flt_{active_dataset}")
        samples = fail_samples if sample_filter.startswith("典型失败") and fail_samples else all_samples

        def _fmt_case(idx: int) -> str:
            r = samples[idx]
            stem = Path(r["image"]).stem
            cat = f" [{r['category']}]" if r.get("category") else ""
            tag = " [典型失败样本]" if stem in CURATED_FAIL_STEMS else ""
            return f"{stem}{cat}{tag}"

        with f_col2:
            sel_idx = st.selectbox("选择测试样本", range(len(samples)), format_func=_fmt_case, key=f"case_{active_dataset}_{sample_filter}")
        sample = samples[sel_idx]
        image_bytes = Path(sample["image"]).read_bytes()
        image_name = Path(sample["image"]).name
        demo_mask_path = sample["mask"]
        demo_roi_path = sample.get("roi") or None

    use_neutral_err_bg = effective_ds in {"monuseg", "drive", "chase_db1"}

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        st.error("无法解码该图像文件，请确认文件未损坏且为有效图像格式。")
        st.stop()

    width, height = image.size
    rgb_native = np.asarray(image, dtype=np.uint8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gt_pil: Image.Image | None = None
    roi_pil: Image.Image | None = None
    if gt_upload is not None:
        try:
            gt_pil = Image.open(gt_upload).convert("L")
            truth_origin = "手动载入的真值掩膜"
        except Exception:
            st.error("无法读取载入的真值掩膜文件。")
    elif demo_mask_path and Path(demo_mask_path).is_file():
        gt_pil = Image.open(demo_mask_path).convert("L")

    if demo_roi_path and Path(demo_roi_path).is_file():
        roi_pil = Image.open(demo_roi_path).convert("L")

    if infer_mode.startswith("单模型"):
        c1, c2 = st.columns([1.4, 1.6])
        with c1:
            sel_method_label = st.selectbox("选择分割算法（5 类共 7 种配置）", SINGLE_METHODS, key=f"m_{active_dataset}")
        method_map = {
            SINGLE_METHODS[0]: "otsu_enhanced",
            SINGLE_METHODS[1]: "otsu_raw",
            SINGLE_METHODS[2]: "unet",
            SINGLE_METHODS[3]: "swin_unet",
            SINGLE_METHODS[4]: "transunet",
            SINGLE_METHODS[5]: "medsam_ft",
            SINGLE_METHODS[6]: "medsam_box",
        }
        m_key = method_map[sel_method_label]
        spec_info = MODEL_SPECS[m_key]

        st.markdown(
            '<div class="model-spec-box">'
            f"<strong>当前模型：{spec_info['name']}</strong> ｜ 类别：{spec_info['category']} ｜ 参数规模：{spec_info['params']}<br/>"
            f"<strong>针对性设计：</strong>{spec_info['adapt'][effective_model_ds]}<br/>"
            f"<strong>训练与选参配置：</strong>{spec_info['train_cfg'][effective_model_ds]} ｜ "
            f"<strong>当前样本：</strong><code>{image_name}</code>（{split_tag}，原始分辨率 {width}×{height}，推理设备 {device.type.upper()}）"
            "</div>",
            unsafe_allow_html=True,
        )

        custom_th_val: float | None = None
        box_xyxy: tuple[int, int, int, int] | None = None

        with c2:
            if m_key in {"unet", "swin_unet", "transunet", "medsam_ft", "medsam_box"}:
                use_custom_th = st.checkbox(
                    "手动调整分割概率阈值（默认采用验证集锁定阈值 τ*）",
                    value=False,
                    key=f"ov_{active_dataset}_{m_key}",
                )
                if use_custom_th:
                    custom_th_val = st.slider("概率阈值 τ", 0.05, 0.95, 0.50, 0.05)

        if m_key == "medsam_box":
            st.markdown("##### 交互式目标提示框坐标设置")
            default_box = (int(width * 0.15), int(height * 0.15), int(width * 0.85), int(height * 0.85))
            if gt_pil is not None:
                use_oracle = st.checkbox("自动提取目标外接矩形框（框提示交互参照）", value=True)
                if use_oracle:
                    gt_arr = np.asarray(gt_pil.resize((width, height), Image.Resampling.NEAREST)) > 0
                    tb = target_box(gt_arr)
                    default_box = tb if tb is not None else (0, 0, width - 1, height - 1)
            bc1, bc2, bc3, bc4 = st.columns(4)
            x0 = bc1.number_input("左边界 X0", 0, max(0, width - 2), int(default_box[0]))
            y0 = bc2.number_input("上边界 Y0", 0, max(0, height - 2), int(default_box[1]))
            x1 = bc3.number_input("右边界 X1", min(width - 1, int(x0) + 1), width - 1, max(int(x0) + 1, int(default_box[2])))
            y1 = bc4.number_input("下边界 Y1", min(height - 1, int(y0) + 1), height - 1, max(int(y0) + 1, int(default_box[3])))
            box_xyxy = (int(x0), int(y0), int(x1), int(y1))

        state_sig = (hashlib.sha256(image_bytes).hexdigest()[:16], effective_ds, m_key, custom_th_val, box_xyxy)
        if st.button("运行分割推理", type="primary", key=f"run_single_{active_dataset}"):
            try:
                with st.spinner("正在执行分割推理…"):
                    pred_nat, pred_256, used_th, note = _run_method(
                        m_key, image, effective_model_ds, device, custom_threshold=custom_th_val, box_xyxy=box_xyxy
                    )
                    st.session_state["single_res"] = (state_sig, pred_nat, pred_256, used_th, note)
            except FileNotFoundError as exc:
                st.warning(str(exc))

        saved_single = st.session_state.get("single_res")
        if saved_single and saved_single[0] == state_sig:
            _, pred_nat, pred_256, used_th, note = saved_single
            if roi_pil is not None:
                r_nat = np.asarray(roi_pil.resize((width, height), Image.Resampling.NEAREST)) > 0
                pred_nat = pred_nat & r_nat

            # Use warm amber-gold (245, 158, 11) for model prediction overlay so it NEVER collides with Blue FN!
            pred_overlay = _make_color_overlay(rgb_native, pred_nat, color=(245, 158, 11))
            if box_xyxy is not None:
                pred_overlay = _draw_box_preview(pred_overlay, box_xyxy)

            if gt_pil is not None:
                m_256, m_nat, gt_nat, roi_nat, (tp_c, fp_c, fn_c) = _score_pair(
                    pred_nat, pred_256, gt_pil, roi_pil, (width, height)
                )
                gt_overlay = _make_color_overlay(rgb_native, gt_nat, color=(34, 197, 94))
                err_map = error_overlay(rgb_native, pred_nat, gt_nat, roi=roi_nat, neutral_bg=use_neutral_err_bg)

                st.markdown(
                    '<div class="legend-box">'
                    '<strong>三视图颜色编码与像素统计（256×256 评估网格）：</strong> '
                    '中图 <span class="dot-pred">■ 琥珀橙 = 模型预测前景</span> ｜ '
                    f'右图 <span class="dot-tp">■ 绿色 TP（准确命中）= {tp_c:,} px</span> ｜ '
                    f'<span class="dot-fp">■ 红色 FP（背景误报）= {fp_c:,} px</span> ｜ '
                    f'<span class="dot-fn">■ 蓝色 FN（漏检目标）= {fn_c:,} px</span>'
                    f" ｜ 标注来源：{truth_origin}</div>",
                    unsafe_allow_html=True,
                )
                v1, v2, v3 = st.columns(3)
                v1.image(gt_overlay, caption="左图：原图 + 真实标注掩膜（绿色）", width="stretch")
                v2.image(pred_overlay, caption=f"中图：模型分割预测叠加（琥珀橙 · {note}）", width="stretch")
                v3.image(err_map, caption="右图：TP(绿准确) / FP(红误报) / FN(蓝漏检) 误差诊断图", width="stretch")

                mc = st.columns(5)
                for idx, k in enumerate(METRIC_ORDER):
                    spec = METRIC_SPECS[k]
                    val = m_256[k]
                    disp = "—" if not np.isfinite(val) else (f"{val:.2f} px" if k == "hd95" else f"{val*100:.2f}%")
                    mc[idx].metric(f"{spec['label']} {spec['direction']}", disp)

                dl1, dl2, dl3, dl4 = st.columns(4)
                stem = Path(image_name).stem
                dl1.download_button("导出分割掩膜 PNG", _png_bytes(pred_nat), f"{stem}_{m_key}_mask.png", "image/png")
                dl2.download_button("导出预测叠加图 PNG", _png_bytes(pred_overlay), f"{stem}_{m_key}_overlay.png", "image/png")
                dl3.download_button("导出误差诊断图 PNG", _png_bytes(err_map), f"{stem}_{m_key}_errormap.png", "image/png")
                hd_str = f"{m_256['hd95']:.2f}" if np.isfinite(m_256["hd95"]) else ""
                csv_single = (
                    "Case,Method,Dice(%),IoU(%),Precision(%),Recall(%),HD95(px)\n"
                    f"{stem},{m_key},{m_256['dice']*100:.2f},{m_256['iou']*100:.2f},"
                    f"{m_256['precision']*100:.2f},{m_256['recall']*100:.2f},{hd_str}\n"
                )
                dl4.download_button(
                    "导出 5 项指标 CSV",
                    csv_single.encode("utf-8-sig"),
                    f"{stem}_{m_key}_metrics.csv",
                    "text/csv",
                )
            else:
                v1, v2, v3 = st.columns(3)
                v1.image(rgb_native, caption="左图：原始输入医学图像（未提供真值掩膜）", width="stretch")
                v2.image(pred_overlay, caption=f"中图：模型分割预测叠加（琥珀橙 · {note}）", width="stretch")
                v3.image((pred_nat.astype(np.uint8) * 255), caption="右图：分割二值掩膜（白色=预测目标；选入真值后生成红绿蓝误差图）", width="stretch")
                dl1, dl2 = st.columns(2)
                stem = Path(image_name).stem
                dl1.download_button("导出分割掩膜 PNG", _png_bytes(pred_nat), f"{stem}_{m_key}_mask.png", "image/png")
                dl2.download_button("导出预测叠加图 PNG", _png_bytes(pred_overlay), f"{stem}_{m_key}_overlay.png", "image/png")

    else:
        multi_sig = (hashlib.sha256(image_bytes).hexdigest()[:16], effective_ds, "five_auto")
        if st.button("运行五类全自动方法同屏对比", type="primary", key=f"run_five_{active_dataset}"):
            try:
                multi_out = {}
                with st.spinner("正在依次执行 5 类全自动方法分割推理…"):
                    for m_key, _ in AUTO_COMPARE_METHODS:
                        multi_out[m_key] = _run_method(m_key, image, effective_model_ds, device)
                st.session_state["multi_res"] = (multi_sig, multi_out)
            except FileNotFoundError as exc:
                st.warning(str(exc))

        saved_multi = st.session_state.get("multi_res")
        if saved_multi and saved_multi[0] == multi_sig:
            _, multi_out = saved_multi
            st.markdown(
                '<div class="legend-box">五类全自动方法同屏误差诊断 ｜ '
                '<span class="dot-tp">■ 绿色 TP = 准确命中</span> ｜ '
                '<span class="dot-fp">■ 红色 FP = 误报多检</span> ｜ '
                '<span class="dot-fn">■ 蓝色 FN = 漏检微小结构</span></div>',
                unsafe_allow_html=True,
            )
            cols = st.columns(6)
            cols[0].image(rgb_native, caption=f"原图 ({Path(image_name).stem})", width="stretch")
            table_rows = []
            for idx, (m_key, m_lbl) in enumerate(AUTO_COMPARE_METHODS, start=1):
                p_nat, p_256, th, _ = multi_out[m_key]
                if gt_pil is not None:
                    m_256, _, gt_nat, roi_nat, _ = _score_pair(p_nat, p_256, gt_pil, roi_pil, (width, height))
                    vis = error_overlay(
                        rgb_native,
                        p_nat & roi_nat if roi_nat is not None else p_nat,
                        gt_nat,
                        roi=roi_nat,
                        neutral_bg=use_neutral_err_bg,
                    )
                    hd_s = f"{m_256['hd95']:.1f}px" if np.isfinite(m_256["hd95"]) else "—"
                    cols[idx].image(vis, caption=f"{m_lbl}\nDice {m_256['dice']*100:.1f}% | HD95 {hd_s}", width="stretch")
                    table_rows.append({
                        "分割方法": m_lbl,
                        "锁定阈值 τ*": f"{th:.2f}",
                        "Dice (%) ↑": round(m_256["dice"] * 100, 2),
                        "IoU (%) ↑": round(m_256["iou"] * 100, 2),
                        "Precision (%) ↑": round(m_256["precision"] * 100, 2),
                        "Recall (%) ↑": round(m_256["recall"] * 100, 2),
                        "HD95 (px) ↓": round(m_256["hd95"], 2) if np.isfinite(m_256["hd95"]) else None,
                    })
                else:
                    vis = _make_color_overlay(rgb_native, p_nat, color=(245, 158, 11))
                    cols[idx].image(vis, caption=f"{m_lbl}（琥珀橙 · 阈值 {th:.2f}）", width="stretch")

            if table_rows:
                df_case = pd.DataFrame(table_rows)
                st.dataframe(df_case, width="stretch", hide_index=True)
                st.download_button(
                    "导出同屏对比指标 CSV",
                    df_case.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"{Path(image_name).stem}_five_models_metrics.csv",
                    mime="text/csv",
                )

# ==================== TAB 2: CLEAN 5-METRIC BENCHMARK TABLE ====================
with tab_bench:
    bench_path = PROJECT_ROOT / "outputs/benchmark_summary.json"
    if bench_path.is_file():
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        bench_key = "chase_db1_zeroshot" if active_dataset == "chase_db1" else active_dataset
        ds_bench = bench["datasets"].get(bench_key, {})
        st.subheader(f"{ds_choice} — 测试集 7 种配置五项标准指标汇总（256×256 统一网格，单图宏平均）")
        rows_all = []
        for mk in ("otsu_raw", "otsu_enhanced", "unet", "swin_unet", "transunet", "medsam_ft", "medsam_box"):
            if mk not in ds_bench:
                continue
            s = ds_bench[mk]
            rows_all.append({
                "分割方法": METHOD_LABELS_BENCH[mk],
                "评测协议": "框提示交互参照*" if mk == "medsam_box" else "全自动 · 零人工提示",
                "锁定阈值 τ*": f"{float(s['threshold']):.2f}",
                "Dice (%) ↑": round(float(s["dice"]) * 100, 2),
                "IoU (%) ↑": round(float(s["iou"]) * 100, 2),
                "Precision (%) ↑": round(float(s["precision"]) * 100, 2),
                "Recall (%) ↑": round(float(s["recall"]) * 100, 2),
                "HD95 (px) ↓": round(float(s["hd95"]), 2) if np.isfinite(float(s["hd95"])) else None,
                "有效样本数": f"{s['hd95_valid_cases']}/{s['cases']}",
            })
        df_bench = pd.DataFrame(rows_all)
        st.dataframe(df_bench, width="stretch", hide_index=True)
        st.download_button(
            "导出当前测试集五项指标汇总 CSV",
            df_bench.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{bench_key}_benchmark_5metrics.csv",
            mime="text/csv",
        )

        if active_dataset == "busi":
            st.subheader("BUSI 乳腺超声测试集病灶面积尺度分层结果")
            strat_rows = []
            for mk, mlbl in AUTO_COMPARE_METHODS:
                st_info = ds_bench[mk]["stratified_by_size"]
                strat_rows.append({
                    "全自动方法": mlbl,
                    "极微病灶 (<3%面积, n=28) Dice (%)": round(float(st_info["micro_lt_3pct"]["dice"]) * 100, 2),
                    "中小病灶 (3%~10%, n=28) Dice (%)": round(float(st_info["small_3_to_10pct"]["dice"]) * 100, 2),
                    "较大病灶 (≥10%, n=41) Dice (%)": round(float(st_info["large_ge_10pct"]["dice"]) * 100, 2),
                    "全体阳性 (n=97) Dice (%)": round(float(st_info["positive_all"]["dice"]) * 100, 2),
                    "正常无病灶零误报率 (n=20) (%)": round(float(st_info["empty_normal"].get("zero_fp_rate", 0.0)) * 100, 1),
                })
            st.dataframe(pd.DataFrame(strat_rows), width="stretch", hide_index=True)

        st.caption(
            "统一评测规范：① 全部模型输出对齐至 256×256 网格（眼底图像限定圆形有效视野 FOV 内统计）；"
            "② 按测试集单图独立计算后再取算术宏平均；"
            "③ 无病灶正常样本预测与真值均为空时记重叠指标 100%、HD95 = 0 px，单侧为空时 HD95 记空并统计有效样本数。"
        )
    else:
        st.info("尚未找到汇总结果文件 `outputs/benchmark_summary.json`。")
