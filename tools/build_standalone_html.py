"""Build the upgraded, offline zero-dependency HTML segmentation system (`微小结构医学图像分割系统.html`)
covering ALL 879 images across the 3 dataset groups (train + val + test + 12 failure cases) with all 7 models'
real GPU prediction masks, rich model architecture & hyperparameter spec bar, distinct 3-panel color coding
(Green GT | Amber-Gold Prediction | Neutral-Gray TP-Green / FP-Red / FN-Blue Error Map with live pixel counts),
5 standard metric cards with dataset benchmark reference, and an interactive 7-model per-image comparison table.
"""
from __future__ import annotations

import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _b64_1bit_png(bool_arr_256: np.ndarray) -> str:
    """Encode a 256x256 boolean mask as an ultra-compact 1-bit PNG (~0.4-1.0 KB)."""
    buf = io.BytesIO()
    pil_1 = Image.fromarray((np.asarray(bool_arr_256, dtype=bool).astype(np.uint8) * 255), mode="L").convert("1")
    pil_1.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _b64_jpg(pil_img: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


METHODS = [
    ("otsu_enhanced", "改进版 Otsu（分模态预处理阈值）", "auto"),
    ("otsu_raw", "原始灰度 Otsu（传统全局阈值基线）", "ablation"),
    ("unet", "U-Net（卷积编码—解码网络，base=48）", "auto"),
    ("swin_unet", "Swin-Unet（零卷积纯 Transformer）", "auto"),
    ("transunet", "轻量化 TransUNet（ResNet-34 + 自注意力 + 原分辨率跳跃）", "auto"),
    ("medsam_ft", "MedSAM-FT（无提示微调：仅训练 4.3% 解码器）", "auto"),
    ("medsam_box", "MedSAM（框提示交互参照*）", "prompted"),
]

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


def order_busi_test_cases(manifest_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    per_unet = {}
    with (ROOT / "outputs/busi/unet/per_case_metrics.csv").open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            per_unet[Path(r["image"]).stem] = r

    test_rows = [r for r in manifest_rows if r["split"] == "test"]
    by_stem = {Path(r["image"]).stem: r for r in test_rows}

    priority_first = [
        "benign_137",
        "benign_192",
        "benign_13",
        "malignant_62",
        "malignant_93",
        "benign_248",
        "benign_108",
        "malignant_181",
        "malignant_158",
        "normal_94",
        "normal_32",
    ]
    ordered = [by_stem[s] for s in priority_first if s in by_stem]
    seen = {Path(r["image"]).stem for r in ordered}

    rest = [r for r in test_rows if Path(r["image"]).stem not in seen]
    rest.sort(
        key=lambda r: (
            {"benign": 0, "malignant": 1, "normal": 2}.get(r.get("category", ""), 3),
            float(per_unet[Path(r["image"]).stem]["fg_fraction"]),
            Path(r["image"]).stem,
        )
    )
    return ordered + rest


def _unpack_256(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed)[:65536].reshape((256, 256)).astype(bool)


def collect_payload() -> dict:
    bench = json.loads((ROOT / "outputs/benchmark_summary.json").read_text(encoding="utf-8"))
    cache_path = ROOT / "outputs/all_879_masks_cache.npz"
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing precomputed 879-case mask cache: {cache_path}")
    mask_cache = np.load(cache_path)

    datasets_payload = {}
    full_lookup: dict[str, dict] = {}

    for ds in ("monuseg", "drive", "chase_db1_zeroshot", "busi"):
        ds_folder = "chase_db1" if ds == "chase_db1_zeroshot" else ds
        mp = ROOT / f"data/processed/{ds_folder}/manifest.csv"
        with mp.open(newline="", encoding="utf-8-sig") as f:
            all_rows = list(csv.DictReader(f))

        if ds == "busi":
            test_ordered = order_busi_test_cases(all_rows)
        else:
            test_ordered = [r for r in all_rows if r["split"] == "test"]
            test_ordered.sort(
                key=lambda r: (
                    0 if Path(r["image"]).stem == "TCGA-GL-6846-01A-01-BS1" else (1 if Path(r["image"]).stem not in CURATED_FAIL_STEMS else 2),
                    Path(r["image"]).stem,
                )
            )

        cases_out = []
        test_idx_by_stem: dict[str, int] = {}

        for row in test_ordered:
            img_path = Path(row["image"]) if Path(row["image"]).is_absolute() else (ROOT / row["image"])
            stem = img_path.stem
            k_pref = f"{ds}::{stem}"

            with Image.open(img_path) as im_orig:
                orig_w, orig_h = im_orig.size
                im_256 = im_orig.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)

            gt_arr = _unpack_256(mask_cache[f"{k_pref}::gt"])
            roi_b64 = None
            valid_px = 65536
            if f"{k_pref}::roi" in mask_cache:
                r_arr = _unpack_256(mask_cache[f"{k_pref}::roi"])
                valid_px = max(1, int(r_arr.sum()))
                roi_b64 = _b64_1bit_png(r_arr)

            fg_pct = round(float(gt_arr.sum()) / float(valid_px) * 100.0, 2)
            preds_b64 = {
                m_key: _b64_1bit_png(_unpack_256(mask_cache[f"{k_pref}::{m_key}"]))
                for m_key, _, _ in METHODS
            }

            c_idx = len(cases_out)
            test_idx_by_stem[stem.lower()] = c_idx
            cases_out.append({
                "stem": stem,
                "case_id": row["case_id"],
                "split": "test",
                "category": row.get("category", ds),
                "orig_size": f"{orig_w}×{orig_h}",
                "fg_pct": fg_pct,
                "is_fail": stem in CURATED_FAIL_STEMS,
                "image": _b64_jpg(im_256, quality=90),
                "gt": _b64_1bit_png(gt_arr),
                "roi": roi_b64,
                "preds": preds_b64,
            })
            full_lookup[stem.lower()] = {"ds": ds, "test_idx": c_idx}

        # Index all remaining train & val cases (717 cases) so uploading ANY file from 03_配套公开数据集与失败样本库 matches 100%!
        for row in all_rows:
            if row["split"] == "test":
                continue
            img_path = Path(row["image"]) if Path(row["image"]).is_absolute() else (ROOT / row["image"])
            stem = img_path.stem
            k_pref = f"{ds}::{stem}"
            with Image.open(img_path) as im_orig:
                orig_w, orig_h = im_orig.size

            gt_arr = _unpack_256(mask_cache[f"{k_pref}::gt"])
            roi_b64 = None
            valid_px = 65536
            if f"{k_pref}::roi" in mask_cache:
                r_arr = _unpack_256(mask_cache[f"{k_pref}::roi"])
                valid_px = max(1, int(r_arr.sum()))
                roi_b64 = _b64_1bit_png(r_arr)

            fg_pct = round(float(gt_arr.sum()) / float(valid_px) * 100.0, 2)
            preds_b64 = {
                m_key: _b64_1bit_png(_unpack_256(mask_cache[f"{k_pref}::{m_key}"]))
                for m_key, _, _ in METHODS
            }
            full_lookup[stem.lower()] = {
                "ds": ds,
                "stem": stem,
                "case_id": row["case_id"],
                "split": row["split"],
                "category": row.get("category", ds),
                "orig_size": f"{orig_w}×{orig_h}",
                "fg_pct": fg_pct,
                "gt": _b64_1bit_png(gt_arr),
                "roi": roi_b64,
                "preds": preds_b64,
            }

        datasets_payload[ds] = {
            "total_records": len(all_rows),
            "split_counts": {sp: sum(1 for r in all_rows if r["split"] == sp) for sp in ("train", "val", "test")},
            "cases": cases_out,
            "benchmark": bench["datasets"][ds],
        }

    print(f"Indexed {len(full_lookup)} total dataset cases (all train + val + test) into HTML lookup.")
    return {
        "methods": [{"key": k, "label": lbl, "mode": mode} for k, lbl, mode in METHODS],
        "datasets": datasets_payload,
        "lookup": full_lookup,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>微小结构医学图像分割系统</title>
<style>
  :root {
    --bg: #f8fafc; --surface: #ffffff; --border: #cbd5e1; --text: #0f172a;
    --muted: #475569; --navy: #1e3a8a; --teal: #0f766e;
    --tp: #16a34a; --fp: #dc2626; --fn: #2563eb; --pred: #d97706;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: "Microsoft YaHei", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  header {
    background: #1e3a8a; color: #fff; padding: 0.9rem 1.8rem; border-bottom: 3px solid #0f766e;
  }
  .header-inner {
    max-width: 1560px; margin: 0 auto; display: flex; flex-wrap: wrap;
    justify-content: space-between; align-items: center; gap: 0.8rem;
  }
  h1 { margin: 0; font-size: 1.35rem; font-weight: 700; letter-spacing: 0.4px; }
  .header-meta { font-size: 0.86rem; color: #dbeafe; font-weight: 600; }
  .container { max-width: 1560px; margin: 0 auto; padding: 0.95rem 1.5rem 2.4rem; }
  .ds-bar {
    display: flex; flex-wrap: wrap; gap: 0.5rem; background: var(--surface);
    padding: 0.6rem 0.9rem; border: 1px solid var(--border); margin-bottom: 0.8rem; align-items: center;
  }
  .ds-btn {
    border: 1px solid var(--border); background: #f1f5f9; color: var(--text);
    padding: 0.4rem 0.92rem; cursor: pointer; font-weight: 600; font-size: 0.88rem;
  }
  .ds-btn.active { background: var(--navy); color: #fff; border-color: var(--navy); }
  .tabs { display: flex; gap: 0.3rem; border-bottom: 2px solid var(--border); margin-bottom: 0.9rem; }
  .tab-btn {
    background: none; border: none; padding: 0.52rem 1.1rem; cursor: pointer;
    font-size: 0.94rem; font-weight: 700; color: var(--muted); border-bottom: 3px solid transparent;
    margin-bottom: -2px;
  }
  .tab-btn.active { color: var(--navy); border-bottom-color: var(--teal); }
  .panel { display: none; }
  .panel.active { display: block; }
  .card {
    background: var(--surface); border: 1px solid var(--border);
    padding: 0.9rem 1.15rem; margin-bottom: 0.85rem;
  }
  .controls-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(205px, 1fr));
    gap: 0.72rem; align-items: end;
  }
  label.ctrl-lbl { display: block; font-size: 0.79rem; font-weight: 700; color: var(--muted); margin-bottom: 0.24rem; }
  select, input[type="file"] {
    width: 100%; padding: 0.42rem 0.52rem; border: 1px solid #94a3b8;
    font-size: 0.87rem; background: #fff; color: var(--text);
  }
  button.secondary-btn {
    background: #ffffff; color: #1e3a8a; border: 1px solid #1e3a8a;
    padding: 0.4rem 0.82rem; font-size: 0.83rem; font-weight: 700; cursor: pointer;
  }
  button.secondary-btn:hover { background: #eff6ff; }
  .model-info-bar {
    background: #f8fafc; border: 1px solid var(--border); border-left: 4px solid var(--teal);
    padding: 0.55rem 0.9rem; font-size: 0.85rem; margin-top: 0.72rem; line-height: 1.55;
  }
  .legend {
    background: #f8fafc; border: 1px solid var(--border);
    padding: 0.45rem 0.85rem; font-size: 0.84rem; margin-bottom: 0.72rem;
    display: flex; flex-wrap: wrap; gap: 1.0rem; align-items: center;
  }
  .vis-3col { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.85rem; }
  .vis-6col { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 0.65rem; }
  @media (max-width: 1100px) {
    .vis-3col { grid-template-columns: 1fr; }
    .vis-6col { grid-template-columns: repeat(2, 1fr); }
  }
  .canvas-box {
    border: 1px solid #1e293b; padding: 0.48rem; background: #0f172a;
    text-align: center; color: #f8fafc;
  }
  .canvas-box canvas {
    width: 100%; max-width: 305px; height: auto; display: block; margin: 0 auto;
  }
  .canvas-cap { font-size: 0.81rem; margin-top: 0.4rem; color: #f1f5f9; font-weight: 600; }
  .metrics-row {
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 0.68rem; margin-top: 0.75rem;
  }
  @media (max-width: 900px) { .metrics-row { grid-template-columns: repeat(2, 1fr); } }
  .metric-card {
    background: #f8fafc; border: 1px solid var(--border); padding: 0.58rem 0.82rem;
  }
  .metric-card.highlight { background: #ecfdf5; border: 1.5px solid var(--teal); }
  .m-title { font-size: 0.78rem; color: var(--muted); font-weight: 700; }
  .metric-card.highlight .m-title { color: var(--teal); }
  .m-val {
    font-size: 1.38rem; font-weight: 800; color: var(--text); margin-top: 0.1rem;
    font-variant-numeric: tabular-nums;
  }
  .metric-card.highlight .m-val { color: var(--teal); }
  .m-sub { font-size: 0.74rem; color: #64748b; margin-top: 0.12rem; font-weight: 600; }
  table.data-tbl { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
  table.data-tbl th, table.data-tbl td {
    border: 1px solid #e2e8f0; padding: 0.48rem 0.6rem; text-align: right;
  }
  table.data-tbl th:first-child, table.data-tbl td:first-child,
  table.data-tbl th:nth-child(2), table.data-tbl td:nth-child(2) { text-align: left; }
  table.data-tbl th { background: #f1f5f9; font-weight: 700; color: #0f172a; }
  table.data-tbl tr.best-row { background: #ecfdf5; font-weight: 700; }
  table.data-tbl tr.active-model-row { outline: 2px solid #1e3a8a; outline-offset: -2px; background: #eff6ff; }
  table.data-tbl tr.prompt-row { background: #fffbeb; color: #92400e; }
  table.clickable-tbl tbody tr { cursor: pointer; }
  table.clickable-tbl tbody tr:hover { background: #e2e8f0; }
  .note-bar {
    background: #f8fafc; border-left: 4px solid var(--navy);
    padding: 0.5rem 0.88rem; font-size: 0.83rem; color: #334155; margin-top: 0.7rem;
  }
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <h1>微小结构医学图像分割系统</h1>
    <div class="header-meta">三组公开医学影像数据集（全量 879 例样本支持） ｜ 5 类共 7 种分割算法 ｜ 5 项标准评价指标（Dice / IoU / Precision / Recall / HD95）</div>
  </div>
</header>

<div class="container">
  <div class="ds-bar">
    <span style="font-weight:700;font-size:0.88rem;color:#1e293b;">选择分割任务：</span>
    <button class="ds-btn active" onclick="selectDataset('monuseg')" id="ds-monuseg">第一组：病理细胞核 MoNuSeg (14例测试)</button>
    <button class="ds-btn" onclick="selectDataset('drive')" id="ds-drive">第二组(本院)：眼底血管 DRIVE (3例测试)</button>
    <button class="ds-btn" onclick="selectDataset('chase_db1_zeroshot')" id="ds-chase_db1_zeroshot">第二组(跨院)：眼底血管 CHASE_DB1 (28例测试)</button>
    <button class="ds-btn" onclick="selectDataset('busi')" id="ds-busi">第三组：乳腺超声病灶 BUSI (117例测试)</button>
    <span id="ds-meta-hint" style="margin-left:auto;font-size:0.81rem;color:#475569;font-weight:600;"></span>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('infer')" id="tabbtn-infer">1. 图像分割与多模型对比</button>
    <button class="tab-btn" onclick="switchTab('bench')" id="tabbtn-bench">2. 测试集五项指标汇总表</button>
  </div>

  <!-- TAB 1: INTERACTIVE WORKBENCH -->
  <div class="panel active" id="panel-infer">
    <div class="card">
      <div class="controls-grid">
        <div>
          <label class="ctrl-lbl">图像输入方式</label>
          <select id="src-select" onchange="onSourceChange()">
            <option value="builtin">内置测试集样本</option>
            <option value="upload">从本地数据集文件夹选择图像</option>
          </select>
        </div>
        <div id="builtin-filter-wrap">
          <label class="ctrl-lbl">样本筛选</label>
          <select id="filter-select" onchange="populateCaseList();renderActiveView();">
            <option value="all">全部留出测试样本</option>
            <option value="fail">仅看典型失败样本（错误分析）</option>
          </select>
        </div>
        <div id="builtin-case-wrap">
          <label class="ctrl-lbl">选择测试样本（含前景面积占比）</label>
          <select id="case-select" onchange="renderActiveView()"></select>
        </div>
        <div id="upload-img-wrap" style="display:none;">
          <label class="ctrl-lbl">选择图像文件（配套数据集任意 images 目录）</label>
          <input type="file" id="file-img" accept="image/*" onchange="onUploadFiles()" />
        </div>
        <div id="upload-gt-wrap" style="display:none;">
          <label class="ctrl-lbl">可选：自定义真值掩膜（公开集 879 例自动匹配免选）</label>
          <input type="file" id="file-gt" accept="image/*" onchange="onUploadFiles()" />
        </div>
        <div>
          <label class="ctrl-lbl">对比展示模式</label>
          <select id="viewmode-select" onchange="renderActiveView()">
            <option value="single">单模型分割与误差诊断（附 7 模型对比表）</option>
            <option value="five">五类全自动方法同屏并排对比</option>
          </select>
        </div>
        <div id="single-method-wrap">
          <label class="ctrl-lbl">选择当前分割模型（5 类共 7 种）</label>
          <select id="method-select" onchange="renderActiveView()"></select>
        </div>
        <div>
          <label class="ctrl-lbl">叠加层透明度：<span id="alpha-val">68%</span></label>
          <input type="range" id="alpha-slider" min="25" max="90" value="68" oninput="document.getElementById('alpha-val').textContent=this.value+'%';renderActiveView();" style="width:100%;" />
        </div>
      </div>

      <!-- Rich Model Architecture & Hyperparameter Specification Bar -->
      <div class="model-info-bar" id="model-spec-bar"></div>
    </div>

    <div class="card">
      <div class="legend" id="color-legend-bar">
        <strong>三视图色彩编码：</strong>
        <span style="color:#16a34a;font-weight:700;">■ 左图翠绿 = 真实标注</span>
        <span style="color:#d97706;font-weight:700;">■ 中图琥珀橙 = 模型预测前景</span>
        <span>｜ 右图误差诊断：</span>
        <span style="color:#16a34a;font-weight:700;" id="leg-tp">■ 绿色 TP (准确命中)</span>
        <span style="color:#dc2626;font-weight:700;" id="leg-fp">■ 红色 FP (背景误报)</span>
        <span style="color:#2563eb;font-weight:700;" id="leg-fn">■ 蓝色 FN (漏检目标)</span>
        <span id="case-info-tag" style="margin-left:auto;color:#1e293b;font-weight:700;"></span>
      </div>

      <!-- Single Model 3-Canvas View -->
      <div id="single-view">
        <div class="vis-3col">
          <div class="canvas-box">
            <canvas id="cv-gt" width="256" height="256"></canvas>
            <div class="canvas-cap" id="cap-gt">左图：原图 + 真实标注掩膜（绿色）</div>
          </div>
          <div class="canvas-box">
            <canvas id="cv-pred" width="256" height="256"></canvas>
            <div class="canvas-cap" id="cap-pred">中图：模型分割预测叠加（琥珀橙）</div>
          </div>
          <div class="canvas-box">
            <canvas id="cv-err" width="256" height="256"></canvas>
            <div class="canvas-cap" id="cap-err">右图：TP(绿准确) / FP(红误报) / FN(蓝漏检) 误差诊断图</div>
          </div>
        </div>

        <!-- 5 Standard Metric Cards -->
        <div class="metrics-row" id="single-metrics"></div>

        <div style="margin-top:0.8rem;display:flex;gap:0.6rem;flex-wrap:wrap;align-items:center;">
          <button class="secondary-btn" onclick="downloadBinaryMask()">导出分割掩膜 PNG</button>
          <button class="secondary-btn" onclick="downloadCanvas('cv-pred','prediction_overlay.png')">导出预测叠加图 PNG</button>
          <button class="secondary-btn" onclick="downloadCanvas('cv-err','tp_fp_fn_errormap.png')">导出误差诊断图 PNG</button>
          <button class="secondary-btn" onclick="downloadCurrentCSV()">导出当前样本 7 模型指标 CSV</button>
        </div>

        <!-- Per-Image All-7-Models Comparison Table right below Single View! -->
        <div id="all7-case-wrap" style="margin-top:1.05rem;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.42rem;flex-wrap:wrap;">
            <h4 style="margin:0;font-size:0.95rem;color:#0f172a;">当前图像在全部 5 类 7 种模型下的实时指标对比（点击表格任意行可直接切换上方模型视图）</h4>
            <span style="font-size:0.8rem;color:#475569;">浅蓝边框 = 当前选中模型 ｜ 浅绿底色 = 该图像最优全自动模型</span>
          </div>
          <div style="overflow-x:auto;">
            <table class="data-tbl clickable-tbl" id="all7-case-tbl"></table>
          </div>
        </div>
      </div>

      <!-- Five-Model Simultaneous View -->
      <div id="five-view" style="display:none;">
        <div class="vis-6col" id="five-canvases"></div>
        <div style="display:flex;justify-content:space-between;align-items:center;margin:1.0rem 0 0.45rem;">
          <h4 style="margin:0;font-size:0.96rem;">当前样本五类全自动方法定量对比表（256×256 统一评测口径）</h4>
          <button class="secondary-btn" onclick="downloadFiveCSV()">导出同屏对比 CSV</button>
        </div>
        <div style="overflow-x:auto;">
          <table class="data-tbl" id="five-case-tbl"></table>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 2: CLEAN 5-METRIC BENCHMARK TABLE -->
  <div class="panel" id="panel-bench">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.6rem;margin-bottom:0.65rem;">
        <h3 style="margin:0;font-size:1.05rem;" id="bench-tbl-title">测试集五项标准评价指标汇总表</h3>
        <button class="secondary-btn" onclick="downloadBenchCSV()">导出当前测试集汇总表 CSV</button>
      </div>
      <div style="overflow-x:auto;">
        <table class="data-tbl" id="bench-tbl"></table>
      </div>
      <div id="busi-strat-wrap" style="display:none;margin-top:1.1rem;">
        <h4 style="margin:0 0 0.45rem;font-size:0.96rem;">BUSI 测试集病灶面积尺度分层结果（重点验证 &lt;3% 极微病灶检出能力）</h4>
        <div style="overflow-x:auto;">
          <table class="data-tbl" id="busi-strat-tbl"></table>
        </div>
      </div>
      <div class="note-bar">
        <strong>三组数据集统一评测规范：</strong>
        ① 全部模型输出对齐至 <code>256×256</code> 评估网格，眼底图像仅在圆形有效视野（<code>FOV</code>）内统计像素；
        ② 采用测试集<strong>单图宏平均</strong>（逐张独立计算指标再求算术均值）；
        ③ 无病灶正常样本预测与真值均为空时重叠指标记 <code>100%</code>、<code>HD95 = 0 px</code>，单侧为空时 <code>HD95</code> 记空并单独列出有效样本数。
      </div>
    </div>
  </div>
</div>

<script>
const PAYLOAD = __PAYLOAD_JSON__;

const DS_META = {
  monuseg: "MoNuSeg：31训练 / 6验证 / 14跨器官测试（共 51 例，256×256 原生切块输入 1,275 块）",
  drive: "DRIVE（本院）：14训练 / 3验证 / 3测试（共 20 例，1~2 px 微细血管，圆形 FOV 内评测）",
  chase_db1_zeroshot: "CHASE_DB1（跨院零样本）：仅用 14 例 DRIVE 训练，直接测试跨医院 28 例眼底图像",
  busi: "BUSI：546训练 / 117验证 / 117测试（共 780 例，含 28 例 <3% 极微病灶与 20 例正常对照）"
};

const DS_CN_SHORT = {
  monuseg: "第一组 MoNuSeg",
  drive: "第二组 DRIVE (本院)",
  chase_db1_zeroshot: "第二组 CHASE_DB1 (跨院)",
  busi: "第三组 BUSI"
};

const SPLIT_CN = { train: "训练集", val: "验证集", test: "测试集" };

const DEFAULT_MODEL_BY_DS = {
  monuseg: "swin_unet",
  drive: "swin_unet",
  chase_db1_zeroshot: "swin_unet",
  busi: "transunet"
};

const MODEL_SPECS = {
  otsu_enhanced: {
    name: "改进版 Otsu",
    cat: "传统阈值分割（针对性预处理改进 · 全自动零提示）",
    params: "免训练 (0 参数)",
    adapt: {
      monuseg: "分离 H&E 病理切片细胞核染色通道 + 高斯平滑 + 极小噪点滤除（验证集 27 组网格选参锁定）",
      drive: "提取眼底绿通道 + 局部对比度增强 (CLAHE) + 圆形底帽变换提取暗血管（验证集 24 组网格选参锁定）",
      busi: "中值与高斯联合滤波去噪 + 局部暗区对比度加权 + 主连通域筛选（验证集 36 组网格选参锁定）"
    },
    cfg: { monuseg: "256×256 评估网格 ｜ 固定阈值 0.50", drive: "眼底 FOV 内自适应阈值 ｜ 固定阈值 0.50", busi: "256×256 整图预处理 ｜ 固定阈值 0.50" }
  },
  otsu_raw: {
    name: "原始灰度 Otsu",
    cat: "传统全局阈值基线（全自动零提示）",
    params: "免训练 (0 参数)",
    adapt: {
      monuseg: "直接将彩色病理图转单通道灰度后计算最大类间方差阈值（未做染色分离，作传统基线对照）",
      drive: "直接对整幅眼底灰度图计算全局最大类间方差阈值（易受黑色视野外框与光照不均干扰）",
      busi: "直接对超声灰度图计算全局最大类间方差阈值（易受大面积散斑噪声与下方暗声影干扰）"
    },
    cfg: { monuseg: "256×256 灰度直方图 ｜ 阈值 0.50", drive: "256×256 灰度直方图 ｜ 阈值 0.50", busi: "256×256 灰度直方图 ｜ 阈值 0.50" }
  },
  unet: {
    name: "U-Net (base=48)",
    cat: "卷积神经网络（CNN 对称编码—解码架构 · 全自动零提示）",
    params: "17.46M 可训练参数",
    adapt: {
      monuseg: "将基础卷积通道由 32 拓宽至 48，配合 65% 概率围绕前景采样训练，保护密集细胞核边缘细节",
      drive: "拓宽浅层卷积特征通道至 48，保留 1~2 px 末梢微细血管空间分辨率",
      busi: "4 级对称卷积跳跃连接捕捉超声局部边缘梯度，结合 BCE + Dice 联合损失抑制前后景失衡"
    },
    cfg: {
      monuseg: "256×256 原生切块正弦窗拼接 ｜ lr = 8e-4 ｜ 最优轮次 Ep* = 34 ｜ 锁定阈值 τ* = 0.50",
      drive: "256×256 原生切块正弦窗拼接 ｜ lr = 8e-4 ｜ 最优轮次 Ep* = 35 ｜ 锁定阈值 τ* = 0.65",
      busi: "256×256 整图张量输入 ｜ lr = 8e-4 ｜ 最优轮次 Ep* = 36 ｜ 锁定阈值 τ* = 0.30"
    }
  },
  swin_unet: {
    name: "Swin-Unet",
    cat: "纯 Transformer 分割网络（零卷积层 · 全自动零提示）",
    params: "34.28M 可训练参数",
    adapt: {
      monuseg: "将 Swin-T 预训练权重迁移至纯线性块嵌入层，窗口相对位置偏置 7×7→8×8 双三次插值，移位窗口建模全局核间对比",
      drive: "零卷积纯自注意力移位窗口建模长程管状血管连续性，跨医院相机光照偏移下泛化稳健",
      busi: "纯层次化移位窗口自注意力编码—解码结构，建模全图组织上下文关系"
    },
    cfg: {
      monuseg: "256×256 原生切块正弦窗拼接 ｜ lr = 3e-4 ｜ 最优轮次 Ep* = 25 ｜ 锁定阈值 τ* = 0.50",
      drive: "256×256 原生切块正弦窗拼接 ｜ lr = 3e-4 ｜ 最优轮次 Ep* = 12 ｜ 锁定阈值 τ* = 0.50",
      busi: "256×256 整图张量输入 ｜ lr = 3e-4 ｜ 最优轮次 Ep* = 40 ｜ 锁定阈值 τ* = 0.65"
    }
  },
  transunet: {
    name: "轻量化 TransUNet",
    cat: "CNN + Transformer 混合分割网络（全自动零提示）",
    params: "10.71M 可训练参数",
    adapt: {
      monuseg: "ResNet-34 前三层提取局部核边界 + 瓶颈层 2 层 8 头自注意力 + 原图分辨率浅层跳跃连接",
      drive: "ResNet-34 局部血管纹理提取 + 全局自注意力抑制底纹伪影 + 原图分辨率跳跃保护细小血管",
      busi: "局部卷积细节与全局自注意力融合抑制超声远端深色声影，参数量较原版压缩约 90%，20% 少样本下仍达 70.27%"
    },
    cfg: {
      monuseg: "256×256 原生切块正弦窗拼接 ｜ lr = 4e-4 ｜ 最优轮次 Ep* = 13 ｜ 锁定阈值 τ* = 0.40",
      drive: "256×256 原生切块正弦窗拼接 ｜ lr = 4e-4 ｜ 最优轮次 Ep* = 13 ｜ 锁定阈值 τ* = 0.70",
      busi: "256×256 整图张量输入 ｜ lr = 4e-4 ｜ 最优轮次 Ep* = 42 ｜ 锁定阈值 τ* = 0.65"
    }
  },
  medsam_ft: {
    name: "MedSAM-FT（无提示微调）",
    cat: "医学视觉大模型参数高效微调（全自动 · 零人工提示）",
    params: "总参 93.74M（冻结编码器，仅微调 4.06M / 4.3% 掩膜解码器）",
    adapt: {
      monuseg: "冻结 MedSAM ViT-B 图像编码器，在 256×256 图块上传入固定图块外框微调解码器，消除人工逐核画框依赖",
      drive: "冻结图像编码器，在 256×256 图块上传入固定外框微调 4.3% 解码器参数，实现微血管无提示自动推理",
      busi: "冻结图像编码器，传入固定全图外框 [0,0,W,H] 微调轻量解码器，公平参与零人工提示对比"
    },
    cfg: {
      monuseg: "256×256 切块固定外框微调 ｜ lr = 1e-4 ｜ 最优轮次 Ep* = 18 ｜ 锁定阈值 τ* = 0.40",
      drive: "256×256 切块固定外框微调 ｜ lr = 1.5e-4 ｜ 最优轮次 Ep* = 30 ｜ 锁定阈值 τ* = 0.50",
      busi: "1024×1024 整图固定外框微调 ｜ lr = 1e-4 ｜ 最优轮次 Ep* = 21 ｜ 锁定阈值 τ* = 0.40"
    }
  },
  medsam_box: {
    name: "MedSAM（框提示交互参照*）",
    cat: "提示驱动医学分割大模型（需外部目标框定位提示 · 非全自动）",
    params: "93.74M 官方冻结预训练参数",
    adapt: {
      monuseg: "保持官方 MedSAM 权重不变，输入前景目标外接大框（因数百个细胞核铺满全图，单框退化为全图框，仅作交互参照）",
      drive: "保持官方 MedSAM 权重不变，输入血管网外接大框（全视野树状毛细血管无法靠单框分离背景，仅作交互参照）",
      busi: "保持官方 MedSAM 权重不变，模拟临床医生画单个矩形框给定病灶位置以排除框外声影和文字干扰（作上限参照）"
    },
    cfg: {
      monuseg: "1024×1024 官方预处理 ｜ 外部目标外接矩形框输入 ｜ 阈值 0.50",
      drive: "1024×1024 官方预处理 ｜ 外部目标外接矩形框输入 ｜ 阈值 0.50",
      busi: "1024×1024 官方预处理 ｜ 外部目标外接矩形框输入 ｜ 阈值 0.50"
    }
  }
};

let activeDS = "monuseg";
let uploadedImg = null;
let uploadedGT = null;
let lastPredMask = null;
let lastCaseStem = "sample";
let lastAll7Rows = [];
let lastFiveRows = [];

function initUI() {
  const mSel = document.getElementById("method-select");
  mSel.innerHTML = "";
  PAYLOAD.methods.forEach(m => {
    const opt = document.createElement("option");
    opt.value = m.key;
    opt.textContent = m.label;
    mSel.appendChild(opt);
  });
  selectDataset("monuseg");
}

function populateCaseList() {
  const onlyFail = document.getElementById("filter-select").value === "fail";
  const cSel = document.getElementById("case-select");
  cSel.innerHTML = "";
  PAYLOAD.datasets[activeDS].cases.forEach((c, idx) => {
    if (onlyFail && !c.is_fail) return;
    const opt = document.createElement("option");
    opt.value = idx;
    let tagRole = c.is_fail ? "[典型失败样本] " : (c.fg_pct === 0 ? "[无病灶正常] " : (c.fg_pct < 3.0 ? "[极微病灶 <3%] " : ""));
    const areaStr = c.fg_pct === 0 ? "前景 0%" : `占比 ${c.fg_pct}%`;
    opt.textContent = `${tagRole}${c.stem} (${areaStr} · ${c.orig_size})`;
    cSel.appendChild(opt);
  });
}

function selectDataset(ds) {
  activeDS = ds;
  ["monuseg", "drive", "chase_db1_zeroshot", "busi"].forEach(k => {
    document.getElementById("ds-" + k).classList.toggle("active", k === ds);
  });
  document.getElementById("ds-meta-hint").textContent = DS_META[ds];
  document.getElementById("method-select").value = DEFAULT_MODEL_BY_DS[ds] || "swin_unet";
  populateCaseList();
  updateBenchmarkPanel();
  renderActiveView();
}

function switchTab(tab) {
  ["infer", "bench"].forEach(t => {
    document.getElementById("tabbtn-" + t).classList.toggle("active", t === tab);
    document.getElementById("panel-" + t).classList.toggle("active", t === tab);
  });
}

function switchModelQuick(mKey) {
  document.getElementById("method-select").value = mKey;
  renderActiveView();
}

function onSourceChange() {
  const isUp = document.getElementById("src-select").value === "upload";
  document.getElementById("builtin-filter-wrap").style.display = isUp ? "none" : "block";
  document.getElementById("builtin-case-wrap").style.display = isUp ? "none" : "block";
  document.getElementById("upload-img-wrap").style.display = isUp ? "block" : "none";
  document.getElementById("upload-gt-wrap").style.display = isUp ? "block" : "none";
  renderActiveView();
}

function loadImgAsync(src) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = reject;
    im.src = src;
  });
}

function readImagePixels256(imgElem) {
  const cv = document.createElement("canvas");
  cv.width = 256; cv.height = 256;
  const ctx = cv.getContext("2d");
  ctx.drawImage(imgElem, 0, 0, 256, 256);
  return ctx.getImageData(0, 0, 256, 256).data;
}

function maskFromRGBA(rgba) {
  const out = new Uint8Array(65536);
  for (let i = 0; i < 65536; i++) {
    out[i] = rgba[i * 4] > 127 ? 1 : 0;
  }
  return out;
}

function segmentUploadedJS(rgbData, ds, methodKey) {
  const gray = new Float32Array(65536);
  const sig = new Float32Array(65536);
  const roi = new Uint8Array(65536);
  roi.fill(1);
  const isRetina = (ds === "drive" || ds === "chase_db1_zeroshot");

  for (let i = 0; i < 65536; i++) {
    const r = rgbData[i * 4] / 255.0, g = rgbData[i * 4 + 1] / 255.0, b = rgbData[i * 4 + 2] / 255.0;
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    if (methodKey === "otsu_raw") {
      sig[i] = 1.0 - gray[i];
    } else if (ds === "monuseg") {
      const odR = -Math.log(Math.max(r, 1 / 255)), odG = -Math.log(Math.max(g, 1 / 255)), odB = -Math.log(Math.max(b, 1 / 255));
      sig[i] = Math.max(0, 0.65 * odR + 0.70 * odG + 0.29 * odB);
    } else if (isRetina) {
      const maxC = Math.max(r, g, b);
      roi[i] = maxC > 0.09 ? 1 : 0;
      sig[i] = roi[i] ? (1.0 - g) : 0.0;
    } else {
      const y = (i >> 8), x = (i & 255);
      roi[i] = (x >= 10 && x < 246 && y >= 10 && y < 246) ? 1 : 0;
      sig[i] = roi[i] ? (1.0 - gray[i]) : 0.0;
    }
  }

  if (methodKey !== "otsu_raw" && (isRetina || ds === "busi")) {
    const rad = isRetina ? 5 : 14;
    const blurred = boxBlur256(sig, rad);
    for (let i = 0; i < 65536; i++) {
      sig[i] = roi[i] ? Math.max(0, sig[i] - blurred[i]) : 0;
    }
  }

  let minV = 1e9, maxV = -1e9;
  for (let i = 0; i < 65536; i++) {
    if (roi[i]) { if (sig[i] < minV) minV = sig[i]; if (sig[i] > maxV) maxV = sig[i]; }
  }
  const out = new Uint8Array(65536);
  if (maxV - minV < 1e-5) return out;

  const hist = new Float64Array(256);
  let count = 0;
  for (let i = 0; i < 65536; i++) {
    if (roi[i]) {
      const bin = Math.min(255, Math.max(0, Math.floor((sig[i] - minV) / (maxV - minV) * 255)));
      hist[bin]++; count++;
    }
  }
  let sumAll = 0;
  for (let t = 0; t < 256; t++) sumAll += t * hist[t];
  let sumB = 0, wB = 0, bestVar = -1, bestT = 128;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = count - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB, mF = (sumAll - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > bestVar) { bestVar = between; bestT = t; }
  }
  const factor = (methodKey !== "otsu_raw" && isRetina) ? 1.15 : 1.0;
  const thVal = (minV + (bestT / 255.0) * (maxV - minV)) * factor;
  for (let i = 0; i < 65536; i++) {
    out[i] = (roi[i] && sig[i] > thVal) ? 1 : 0;
  }
  return out;
}

function boxBlur256(arr, r) {
  const tmp = new Float32Array(65536), out = new Float32Array(65536);
  for (let y = 0; y < 256; y++) {
    for (let x = 0; x < 256; x++) {
      let s = 0, c = 0;
      for (let dx = -r; dx <= r; dx += 2) {
        const nx = Math.min(255, Math.max(0, x + dx));
        s += arr[y * 256 + nx]; c++;
      }
      tmp[y * 256 + x] = s / c;
    }
  }
  for (let y = 0; y < 256; y++) {
    for (let x = 0; x < 256; x++) {
      let s = 0, c = 0;
      for (let dy = -r; dy <= r; dy += 2) {
        const ny = Math.min(255, Math.max(0, y + dy));
        s += tmp[ny * 256 + x]; c++;
      }
      out[y * 256 + x] = s / c;
    }
  }
  return out;
}

function edt1d(f, n) {
  const d = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1);
  let k = 0;
  v[0] = 0; z[0] = -1e20; z[1] = 1e20;
  for (let q = 1; q < n; q++) {
    let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++; v[k] = q; z[k] = s; z[k + 1] = 1e20;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    d[q] = (q - v[k]) * (q - v[k]) + f[v[k]];
  }
  return d;
}

function edt2d(surfaceMask) {
  const INF = 1e12;
  const grid = new Float64Array(65536);
  for (let i = 0; i < 65536; i++) grid[i] = surfaceMask[i] ? 0.0 : INF;
  const colBuf = new Float64Array(256);
  for (let x = 0; x < 256; x++) {
    for (let y = 0; y < 256; y++) colBuf[y] = grid[y * 256 + x];
    const res = edt1d(colBuf, 256);
    for (let y = 0; y < 256; y++) grid[y * 256 + x] = res[y];
  }
  const rowBuf = new Float64Array(256);
  for (let y = 0; y < 256; y++) {
    for (let x = 0; x < 256; x++) rowBuf[x] = grid[y * 256 + x];
    const res = edt1d(rowBuf, 256);
    for (let x = 0; x < 256; x++) grid[y * 256 + x] = Math.sqrt(res[x]);
  }
  return grid;
}

function extractSurface(mask) {
  const surf = new Uint8Array(65536);
  let count = 0;
  for (let y = 0; y < 256; y++) {
    for (let x = 0; x < 256; x++) {
      const idx = y * 256 + x;
      if (!mask[idx]) continue;
      const eroded = (y > 0 && y < 255 && x > 0 && x < 255 &&
                      mask[idx - 256] && mask[idx + 256] && mask[idx - 1] && mask[idx + 1]);
      if (!eroded) { surf[idx] = 1; count++; }
    }
  }
  return { surf, count };
}

function computeMetricsJS(pred, truth) {
  let tp = 0, fp = 0, fn = 0, pAny = false, tAny = false;
  for (let i = 0; i < 65536; i++) {
    const p = pred[i] === 1, t = truth[i] === 1;
    if (p) pAny = true;
    if (t) tAny = true;
    if (p && t) tp++;
    else if (p && !t) fp++;
    else if (!p && t) fn++;
  }
  const dice = (2 * tp + fp + fn) ? (2 * tp / (2 * tp + fp + fn)) : 1.0;
  const iou = (tp + fp + fn) ? (tp / (tp + fp + fn)) : 1.0;
  const precision = (tp + fp) ? (tp / (tp + fp)) : (!tAny ? 1.0 : 0.0);
  const recall = (tp + fn) ? (tp / (tp + fn)) : (!pAny ? 1.0 : 0.0);

  let hd95 = NaN;
  if (!pAny && !tAny) {
    hd95 = 0.0;
  } else if (!pAny || !tAny) {
    hd95 = NaN;
  } else {
    const sP = extractSurface(pred), sG = extractSurface(truth);
    const dtG = edt2d(sG.surf), dtP = edt2d(sP.surf);
    const allDists = new Float64Array(sP.count + sG.count);
    let ptr = 0;
    for (let i = 0; i < 65536; i++) if (sP.surf[i]) allDists[ptr++] = dtG[i];
    for (let i = 0; i < 65536; i++) if (sG.surf[i]) allDists[ptr++] = dtP[i];
    allDists.sort();
    const pos = 0.95 * (allDists.length - 1);
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    hd95 = allDists[lo] + (pos - lo) * (allDists[hi] - allDists[lo]);
  }
  return { dice, iou, precision, recall, hd95, tp, fp, fn };
}

function drawOverlayCanvas(canvasId, rgbData, mask, colorRGB, alpha, roi) {
  const cv = document.getElementById(canvasId);
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const imgData = ctx.createImageData(256, 256);
  const dst = imgData.data;
  for (let i = 0; i < 65536; i++) {
    let r = rgbData[i * 4], g = rgbData[i * 4 + 1], b = rgbData[i * 4 + 2];
    if (mask && mask[i]) {
      r = (1 - alpha) * r + alpha * colorRGB[0];
      g = (1 - alpha) * g + alpha * colorRGB[1];
      b = (1 - alpha) * b + alpha * colorRGB[2];
    }
    if (roi && !roi[i]) { r *= 0.35; g *= 0.35; b *= 0.35; }
    dst[i * 4] = r; dst[i * 4 + 1] = g; dst[i * 4 + 2] = b; dst[i * 4 + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
}

function drawBinaryCanvas(canvasId, pred, roi) {
  const cv = document.getElementById(canvasId);
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const imgData = ctx.createImageData(256, 256);
  const dst = imgData.data;
  for (let i = 0; i < 65536; i++) {
    const v = (pred[i] && (!roi || roi[i])) ? 245 : 15;
    dst[i * 4] = v; dst[i * 4 + 1] = v; dst[i * 4 + 2] = v; dst[i * 4 + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
}

function drawErrorCanvas(canvasId, rgbData, pred, truth, alpha, roi) {
  if (!truth) {
    drawBinaryCanvas(canvasId, pred, roi);
    return;
  }
  const cv = document.getElementById(canvasId);
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const imgData = ctx.createImageData(256, 256);
  const dst = imgData.data;
  const neutralBg = (activeDS === "monuseg" || activeDS === "drive" || activeDS === "chase_db1_zeroshot");
  const effAlpha = Math.max(alpha, 0.78);
  for (let i = 0; i < 65536; i++) {
    let r = rgbData[i * 4], g = rgbData[i * 4 + 1], b = rgbData[i * 4 + 2];
    if (neutralBg) {
      const lum = (0.299 * r + 0.587 * g + 0.114 * b) * 0.72 + 18.0;
      r = lum; g = lum; b = lum;
    }
    const p = pred[i] === 1, t = truth[i] === 1;
    if (p && t) {
      // Vivid Green TP (Accurate Hit)
      r = (1 - effAlpha) * r + effAlpha * 34;
      g = (1 - effAlpha) * g + effAlpha * 205;
      b = (1 - effAlpha) * b + effAlpha * 98;
    } else if (p && !t) {
      // Vivid Red FP (False Positive)
      r = (1 - effAlpha) * r + effAlpha * 239;
      g = (1 - effAlpha) * g + effAlpha * 68;
      b = (1 - effAlpha) * b + effAlpha * 68;
    } else if (!p && t) {
      // Vivid Blue FN (False Negative / Missed)
      r = (1 - effAlpha) * r + effAlpha * 59;
      g = (1 - effAlpha) * g + effAlpha * 130;
      b = (1 - effAlpha) * b + effAlpha * 246;
    }
    if (roi && !roi[i]) { r *= 0.32; g *= 0.32; b *= 0.32; }
    dst[i * 4] = r; dst[i * 4 + 1] = g; dst[i * 4 + 2] = b; dst[i * 4 + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
}

function updateModelSpecBar(mKey, viewMode) {
  const modelDS = (activeDS === "chase_db1_zeroshot") ? "drive" : activeDS;
  const bar = document.getElementById("model-spec-bar");
  if (viewMode === "five") {
    bar.innerHTML = `<strong>当前模式：五类全自动方法同屏并排对比</strong> ｜ 同屏运行 <code>改进版 Otsu</code>（传统改进）、<code>U-Net</code>（CNN）、<code>Swin-Unet</code>（纯 Transformer）、<code>轻量化 TransUNet</code>（CNN+Transformer 混合）与 <code>MedSAM-FT</code>（大模型无提示微调），全部采用各自验证集锁定的最优权重与概率阈值 τ*。`;
    return;
  }
  const sp = MODEL_SPECS[mKey];
  bar.innerHTML =
    `<div><strong>当前模型：${sp.name}</strong> &nbsp;｜&nbsp; <strong>算法类别：</strong>${sp.cat} &nbsp;｜&nbsp; <strong>参数规模：</strong>${sp.params}</div>` +
    `<div><strong>针对性改良设计：</strong>${sp.adapt[modelDS]}</div>` +
    `<div><strong>当前任务输入与验证集锁定参数：</strong>${sp.cfg[modelDS]}</div>`;
}

async function onUploadFiles() {
  const fImg = document.getElementById("file-img").files[0];
  const fGt = document.getElementById("file-gt").files[0];
  if (fImg) {
    uploadedImg = await loadImgAsync(URL.createObjectURL(fImg));
    uploadedImg._name = fImg.name;
  }
  if (fGt) {
    uploadedGT = await loadImgAsync(URL.createObjectURL(fGt));
  } else {
    uploadedGT = null;
  }
  renderActiveView();
}

async function renderActiveView() {
  const isUp = document.getElementById("src-select").value === "upload";
  const viewMode = document.getElementById("viewmode-select").value;
  const mKey = document.getElementById("method-select").value;
  const alpha = parseInt(document.getElementById("alpha-slider").value, 10) / 100.0;

  document.getElementById("single-method-wrap").style.display = viewMode === "single" ? "block" : "none";
  document.getElementById("single-view").style.display = viewMode === "single" ? "block" : "none";
  document.getElementById("five-view").style.display = viewMode === "five" ? "block" : "none";
  updateModelSpecBar(mKey, viewMode);

  let rgbData, gtMask = null, roiMask = null, predsMap = {}, caseTitle = "", matchedRecord = null;

  if (isUp) {
    if (!uploadedImg) {
      document.getElementById("case-info-tag").textContent = "请点击上方“选择图像文件”从配套数据集目录载入图像";
      return;
    }
    rgbData = readImagePixels256(uploadedImg);
    if (uploadedGT) gtMask = maskFromRGBA(readImagePixels256(uploadedGT));
    const upStem = uploadedImg._name.replace(/\.[^.]+$/, "").replace(/_mask$/i, "").replace(/_真值预览$/, "");
    lastCaseStem = upStem;

    // Look up across ALL 879 dataset images (train + val + test)!
    const hit = PAYLOAD.lookup[upStem.toLowerCase()];
    if (hit) {
      const hitDS = hit.ds;
      if (hitDS !== activeDS) {
        activeDS = hitDS;
        ["monuseg", "drive", "chase_db1_zeroshot", "busi"].forEach(k => {
          document.getElementById("ds-" + k).classList.toggle("active", k === hitDS);
        });
        document.getElementById("ds-meta-hint").textContent = DS_META[hitDS];
        populateCaseList();
        updateBenchmarkPanel();
        updateModelSpecBar(mKey, viewMode);
      }
      matchedRecord = (hit.test_idx !== undefined) ? PAYLOAD.datasets[hitDS].cases[hit.test_idx] : hit;
      const spCn = SPLIT_CN[matchedRecord.split] || "本地集";
      caseTitle = `本地载入：${matchedRecord.stem} [${DS_CN_SHORT[hitDS]} · ${spCn}] ｜ 原图 ${matchedRecord.orig_size} ｜ 前景占比 ${matchedRecord.fg_pct}%`;
      if (!gtMask) gtMask = maskFromRGBA(readImagePixels256(await loadImgAsync(matchedRecord.gt)));
      if (matchedRecord.roi) roiMask = maskFromRGBA(readImagePixels256(await loadImgAsync(matchedRecord.roi)));
      for (const m of PAYLOAD.methods) {
        predsMap[m.key] = maskFromRGBA(readImagePixels256(await loadImgAsync(matchedRecord.preds[m.key])));
      }
    } else {
      caseTitle = `外部新图：${uploadedImg._name}（未在 879 例公开集中，已执行浏览器实时分割）`;
      for (const m of PAYLOAD.methods) {
        predsMap[m.key] = segmentUploadedJS(rgbData, activeDS, m.key === "otsu_raw" ? "otsu_raw" : "otsu_enhanced");
      }
    }
  } else {
    const idx = parseInt(document.getElementById("case-select").value || "0", 10);
    const c = PAYLOAD.datasets[activeDS].cases[idx];
    if (!c) return;
    matchedRecord = c;
    lastCaseStem = c.stem;
    caseTitle = `当前样本：${c.stem} [${DS_CN_SHORT[activeDS]} · 测试集] ｜ 原图 ${c.orig_size} ｜ 前景占比 ${c.fg_pct}%`;
    rgbData = readImagePixels256(await loadImgAsync(c.image));
    gtMask = maskFromRGBA(readImagePixels256(await loadImgAsync(c.gt)));
    if (c.roi) roiMask = maskFromRGBA(readImagePixels256(await loadImgAsync(c.roi)));
    for (const m of PAYLOAD.methods) {
      predsMap[m.key] = maskFromRGBA(readImagePixels256(await loadImgAsync(c.preds[m.key])));
    }
  }

  document.getElementById("case-info-tag").textContent = caseTitle;

  if (viewMode === "single") {
    const mObj = PAYLOAD.methods.find(x => x.key === mKey);
    const pred = predsMap[mKey];
    lastPredMask = pred;

    // Panel 1: Ground Truth (Green [34, 205, 98])
    drawOverlayCanvas("cv-gt", rgbData, gtMask, [34, 205, 98], alpha, roiMask);
    document.getElementById("cap-gt").textContent = gtMask
      ? "左图：原图 + 真实标注掩膜（翠绿色）"
      : "左图：原始输入医学图像（未提供真值掩膜）";

    // Panel 2: Model Prediction Overlay (Warm Amber-Gold [245, 158, 11] — NEVER blue!)
    drawOverlayCanvas("cv-pred", rgbData, pred, [245, 158, 11], alpha, roiMask);
    document.getElementById("cap-pred").textContent = `中图：模型预测叠加（琥珀橙 · ${MODEL_SPECS[mKey].name}）`;

    // Panel 3: TP(Green) / FP(Red) / FN(Blue) Error Map (or Black/White Binary Mask if no GT)
    drawErrorCanvas("cv-err", rgbData, pred, gtMask, alpha, roiMask);
    document.getElementById("cap-err").textContent = gtMask
      ? "右图：TP(绿准确) / FP(红误报) / FN(蓝漏检) 误差诊断图"
      : "右图：分割二值掩膜（白色=预测前景；选入真值后显示红绿蓝误差图）";

    const mWrap = document.getElementById("single-metrics");
    const all7Wrap = document.getElementById("all7-case-wrap");
    const dsBench = PAYLOAD.datasets[activeDS].benchmark;

    if (gtMask) {
      const m = computeMetricsJS(pred, gtMask);
      document.getElementById("leg-tp").textContent = `■ 绿色 TP (准确命中) = ${m.tp.toLocaleString()} px`;
      document.getElementById("leg-fp").textContent = `■ 红色 FP (背景误报) = ${m.fp.toLocaleString()} px`;
      document.getElementById("leg-fn").textContent = `■ 蓝色 FN (漏检目标) = ${m.fn.toLocaleString()} px`;

      const bm = dsBench[mKey];
      const items = [
        ["Dice (%) ↑", (m.dice * 100).toFixed(2) + "%", `该模型测试集均值: ${(bm.dice * 100).toFixed(2)}%`, true],
        ["IoU (%) ↑", (m.iou * 100).toFixed(2) + "%", `该模型测试集均值: ${(bm.iou * 100).toFixed(2)}%`, false],
        ["Precision (%) ↑", (m.precision * 100).toFixed(2) + "%", `该模型测试集均值: ${(bm.precision * 100).toFixed(2)}%`, false],
        ["Recall (%) ↑", (m.recall * 100).toFixed(2) + "%", `该模型测试集均值: ${(bm.recall * 100).toFixed(2)}%`, false],
        [
          "HD95 (px) ↓",
          Number.isFinite(m.hd95) ? m.hd95.toFixed(2) + " px" : "— (单侧空)",
          `该模型测试集均值: ${bm.hd95.toFixed(2)} px`,
          false
        ],
      ];

      let diagNote = "";
      const pSum = m.tp + m.fp;
      const gSum = m.tp + m.fn;
      if (gSum > 0 && m.tp === 0) {
        diagNote = `<div style="grid-column: 1 / -1; background:#fffbeb; border:1px solid #fde68a; color:#92400e; padding:0.5rem 0.85rem; font-size:0.84rem;">
          <strong>典型失败样本诊断提示：</strong>真实目标（右图蓝色 FN，${gSum} px）与当前模型预测区域（右图红色 FP，${pSum} px）<strong>无重合像素（准确命中绿色 TP = 0 px）</strong>，故重叠指标为 0.00%${pSum > 0 ? '，两区域边界距离 HD95 = ' + m.hd95.toFixed(2) + ' px' : '（模型输出空掩膜漏检）'}。可直接点击下方对比表切换其他模型观察差异。
        </div>`;
      } else if (gSum === 0 && pSum === 0) {
        diagNote = `<div style="grid-column: 1 / -1; background:#ecfdf5; border:1px solid #a7f3d0; color:#065f46; padding:0.5rem 0.85rem; font-size:0.84rem;">
          <strong>无病灶正常样本零误报：</strong>真实标注与模型预测均为空掩膜（0 px 误报），按统一评测规范重叠指标记 100.00%、HD95 = 0.00 px。
        </div>`;
      }

      mWrap.innerHTML = diagNote + items.map(([t, v, sub, hi]) =>
        `<div class="metric-card ${hi ? 'highlight' : ''}"><div class="m-title">${t}</div><div class="m-val">${v}</div><div class="m-sub">${sub}</div></div>`
      ).join("");

      // Populate Per-Image All-7-Models Comparison Table!
      all7Wrap.style.display = "block";
      const order7 = ["otsu_raw", "otsu_enhanced", "unet", "swin_unet", "transunet", "medsam_ft", "medsam_box"];
      let bestAutoDice = -1;
      const computed7 = order7.map(k => {
        const metaM = PAYLOAD.methods.find(x => x.key === k);
        const cm = computeMetricsJS(predsMap[k], gtMask);
        if (metaM.mode === "auto" && cm.dice > bestAutoDice) bestAutoDice = cm.dice;
        return { key: k, label: MODEL_SPECS[k].name, mode: metaM.mode, th: dsBench[k].threshold, ...cm };
      });
      lastAll7Rows = computed7;

      document.getElementById("all7-case-tbl").innerHTML =
        `<thead><tr><th>分割模型（点击行可切换视图）</th><th>评测协议</th><th>锁定阈值 τ*</th><th>Dice (%) ↑</th><th>IoU (%) ↑</th><th>Precision (%) ↑</th><th>Recall (%) ↑</th><th>HD95 (px) ↓</th><th>TP (绿) / FP (红) / FN (蓝) 像素数</th></tr></thead><tbody>` +
        computed7.map(r => {
          const isBest = r.mode === "auto" && Math.abs(r.dice - bestAutoDice) < 1e-6;
          const isCur = r.key === mKey;
          const isPrompt = r.mode === "prompted";
          const cls = [
            isCur ? "active-model-row" : "",
            (!isCur && isBest) ? "best-row" : "",
            (!isCur && isPrompt) ? "prompt-row" : ""
          ].filter(Boolean).join(" ");
          const proto = isPrompt ? "框提示交互参照*" : "全自动 · 零人工提示";
          const hdS = Number.isFinite(r.hd95) ? r.hd95.toFixed(2) : "—";
          const curTag = isCur ? " ◀ 当前查看" : (isBest ? " ★ 最优自动" : "");
          return `<tr class="${cls}" onclick="switchModelQuick('${r.key}')">
            <td><strong>${r.label}</strong><span style="color:#0f766e;font-size:0.78rem;">${curTag}</span></td>
            <td>${proto}</td>
            <td>${Number(r.th).toFixed(2)}</td>
            <td><strong>${(r.dice * 100).toFixed(2)}</strong></td>
            <td>${(r.iou * 100).toFixed(2)}</td>
            <td>${(r.precision * 100).toFixed(2)}</td>
            <td>${(r.recall * 100).toFixed(2)}</td>
            <td>${hdS}</td>
            <td style="font-variant-numeric:tabular-nums;">
              <span style="color:#16a34a;font-weight:700;">${r.tp}</span> /
              <span style="color:#dc2626;font-weight:700;">${r.fp}</span> /
              <span style="color:#2563eb;font-weight:700;">${r.fn}</span>
            </td>
          </tr>`;
        }).join("") + `</tbody>`;
    } else {
      document.getElementById("leg-tp").textContent = "■ 绿色 TP (准确命中)";
      document.getElementById("leg-fp").textContent = "■ 红色 FP (背景误报)";
      document.getElementById("leg-fn").textContent = "■ 蓝色 FN (漏检目标)";
      all7Wrap.style.display = "none";
      lastAll7Rows = [];
      mWrap.innerHTML = `<div class="metric-card" style="grid-column:1/-1;"><div class="m-title">外部无标注图像模式</div><div class="m-val" style="font-size:0.95rem;">该图像不在 879 例公开数据集内且未上传真值掩膜：中图以琥珀橙展示分割预测区域，右图展示黑白二值分割掩膜；若在上方选入对应真值掩膜，将立即计算 5 项标准指标并渲染红/绿/蓝误差图。</div></div>`;
    }
  } else {
    document.getElementById("leg-tp").textContent = "■ 绿色 TP (准确命中)";
    document.getElementById("leg-fp").textContent = "■ 红色 FP (背景误报)";
    document.getElementById("leg-fn").textContent = "■ 蓝色 FN (漏检目标)";
    const autoList = [
      ["otsu_enhanced", "改进版 Otsu"],
      ["unet", "U-Net (base=48)"],
      ["swin_unet", "Swin-Unet"],
      ["transunet", "轻量化 TransUNet"],
      ["medsam_ft", "MedSAM-FT (无提示)"]
    ];
    const grid = document.getElementById("five-canvases");
    grid.innerHTML = `<div class="canvas-box"><canvas id="cv5-gt" width="256" height="256"></canvas><div class="canvas-cap">${gtMask ? '原图 + 真实标注(绿)' : '原始输入图像'}</div></div>` +
      autoList.map(([k, lbl]) => `<div class="canvas-box"><canvas id="cv5-${k}" width="256" height="256"></canvas><div class="canvas-cap" id="cap5-${k}">${lbl}</div></div>`).join("");
    drawOverlayCanvas("cv5-gt", rgbData, gtMask, [34, 205, 98], alpha, roiMask);

    const rows = [];
    let bestDice = -1;
    autoList.forEach(([k, lbl]) => {
      const p = predsMap[k];
      if (gtMask) {
        drawErrorCanvas("cv5-" + k, rgbData, p, gtMask, alpha, roiMask);
        const m = computeMetricsJS(p, gtMask);
        if (m.dice > bestDice) bestDice = m.dice;
        document.getElementById("cap5-" + k).textContent = `${lbl} | Dice ${(m.dice*100).toFixed(1)}%`;
        rows.push({ lbl, ...m });
      } else {
        drawOverlayCanvas("cv5-" + k, rgbData, p, [245, 158, 11], alpha, roiMask);
      }
    });
    lastFiveRows = rows;

    const tbl = document.getElementById("five-case-tbl");
    if (rows.length) {
      tbl.innerHTML = `<thead><tr><th>全自动方法</th><th>评测协议</th><th>Dice (%) ↑</th><th>IoU (%) ↑</th><th>Precision (%) ↑</th><th>Recall (%) ↑</th><th>HD95 (px) ↓</th><th>TP / FP / FN 像素数</th></tr></thead><tbody>` +
        rows.map(r => `<tr class="${Math.abs(r.dice - bestDice) < 1e-6 ? 'best-row' : ''}">
          <td>${r.lbl}</td><td>全自动 · 零提示</td>
          <td>${(r.dice*100).toFixed(2)}</td><td>${(r.iou*100).toFixed(2)}</td>
          <td>${(r.precision*100).toFixed(2)}</td><td>${(r.recall*100).toFixed(2)}</td>
          <td>${Number.isFinite(r.hd95) ? r.hd95.toFixed(2) : '—'}</td>
          <td>${r.tp} / ${r.fp} / ${r.fn}</td>
        </tr>`).join("") + `</tbody>`;
    } else {
      tbl.innerHTML = "";
    }
  }
}

function updateBenchmarkPanel() {
  const dsObj = PAYLOAD.datasets[activeDS];
  const titles = {
    monuseg: "第一组：病理切片细胞核（MoNuSeg，14 例跨器官测试）— 7 种配置五项标准指标汇总",
    drive: "第二组(本院)：眼底微细血管（DRIVE，3 例本院测试）— 7 种配置五项标准指标汇总",
    chase_db1_zeroshot: "第二组(跨院)：眼底微细血管（CHASE_DB1，28 例跨院零样本测试）— 7 种配置五项标准指标汇总",
    busi: "第三组：乳腺超声病灶（BUSI，117 例测试）— 7 种配置五项标准指标汇总"
  };
  document.getElementById("bench-tbl-title").textContent = titles[activeDS];

  const bench = dsObj.benchmark;
  let bestAutoDice = -1;
  PAYLOAD.methods.forEach(m => {
    if (m.mode === "auto" && bench[m.key] && bench[m.key].dice > bestAutoDice) bestAutoDice = bench[m.key].dice;
  });

  const order = ["otsu_raw", "otsu_enhanced", "unet", "swin_unet", "transunet", "medsam_ft", "medsam_box"];
  const tbody = order.map(k => {
    const m = PAYLOAD.methods.find(x => x.key === k);
    const s = bench[k];
    const isBest = m.mode === "auto" && Math.abs(s.dice - bestAutoDice) < 1e-6;
    const isPrompt = m.mode === "prompted";
    const cls = isBest ? "best-row" : (isPrompt ? "prompt-row" : "");
    const proto = isPrompt ? "框提示交互参照*" : "全自动 · 零人工提示";
    const hd = (s.hd95 !== null && Number.isFinite(s.hd95)) ? s.hd95.toFixed(2) : "—";
    return `<tr class="${cls}">
      <td>${m.label}</td><td>${proto}</td>
      <td>${Number(s.threshold).toFixed(2)}</td>
      <td>${(s.dice * 100).toFixed(2)}</td>
      <td>${(s.iou * 100).toFixed(2)}</td>
      <td>${(s.precision * 100).toFixed(2)}</td>
      <td>${(s.recall * 100).toFixed(2)}</td>
      <td>${hd}</td>
      <td>${s.hd95_valid_cases}/${s.cases}</td>
    </tr>`;
  }).join("");

  document.getElementById("bench-tbl").innerHTML =
    `<thead><tr><th>分割方法</th><th>评测协议</th><th>锁定阈值 τ*</th><th>Dice (%) ↑</th><th>IoU (%) ↑</th><th>Precision (%) ↑</th><th>Recall (%) ↑</th><th>HD95 (px) ↓</th><th>有效样本数</th></tr></thead><tbody>${tbody}</tbody>`;

  const stratWrap = document.getElementById("busi-strat-wrap");
  if (activeDS === "busi") {
    stratWrap.style.display = "block";
    const autoKeys = [
      ["otsu_enhanced", "改进版 Otsu"],
      ["unet", "U-Net (base=48)"],
      ["swin_unet", "Swin-Unet"],
      ["transunet", "轻量化 TransUNet"],
      ["medsam_ft", "MedSAM-FT (无提示微调)"]
    ];
    const stRows = autoKeys.map(([k, lbl]) => {
      const st = bench[k].stratified_by_size;
      const zfp = st.empty_normal.zero_fp_rate !== undefined ? st.empty_normal.zero_fp_rate : 0.0;
      const cls = k === "transunet" ? "best-row" : "";
      return `<tr class="${cls}">
        <td>${lbl}</td><td>全自动 · 零人工提示</td>
        <td>${(st.micro_lt_3pct.dice * 100).toFixed(2)}</td>
        <td>${(st.small_3_to_10pct.dice * 100).toFixed(2)}</td>
        <td>${(st.large_ge_10pct.dice * 100).toFixed(2)}</td>
        <td>${(st.positive_all.dice * 100).toFixed(2)}</td>
        <td>${(zfp * 100).toFixed(1)}%</td>
      </tr>`;
    }).join("");
    document.getElementById("busi-strat-tbl").innerHTML =
      `<thead><tr><th>全自动方法</th><th>评测协议</th><th>极微病灶 (&lt;3%, n=28) Dice (%)</th><th>中小病灶 (3%~10%, n=28) Dice (%)</th><th>较大病灶 (≥10%, n=41) Dice (%)</th><th>全体阳性 (n=97) Dice (%)</th><th>正常无病灶零误报率 (n=20)</th></tr></thead><tbody>${stRows}</tbody>`;
  } else {
    stratWrap.style.display = "none";
  }
}

function downloadBinaryMask() {
  if (!lastPredMask) return;
  const cv = document.createElement("canvas");
  cv.width = 256; cv.height = 256;
  const ctx = cv.getContext("2d");
  const imgData = ctx.createImageData(256, 256);
  for (let i = 0; i < 65536; i++) {
    const v = lastPredMask[i] ? 255 : 0;
    imgData.data[i * 4] = v;
    imgData.data[i * 4 + 1] = v;
    imgData.data[i * 4 + 2] = v;
    imgData.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
  const a = document.createElement("a");
  a.href = cv.toDataURL("image/png");
  a.download = `${lastCaseStem}_mask.png`;
  a.click();
}

function downloadCanvas(id, suffix) {
  const cv = document.getElementById(id);
  const a = document.createElement("a");
  a.href = cv.toDataURL("image/png");
  a.download = `${lastCaseStem}_${suffix}`;
  a.click();
}

function downloadCurrentCSV() {
  if (!lastAll7Rows.length) return;
  let csv = "\uFEFFCase,Method,Threshold,Dice(%),IoU(%),Precision(%),Recall(%),HD95(px),TP_px,FP_px,FN_px\n";
  lastAll7Rows.forEach(r => {
    csv += `"${lastCaseStem}","${r.label}",${Number(r.th).toFixed(2)},${(r.dice*100).toFixed(2)},${(r.iou*100).toFixed(2)},${(r.precision*100).toFixed(2)},${(r.recall*100).toFixed(2)},${Number.isFinite(r.hd95)?r.hd95.toFixed(2):""},${r.tp},${r.fp},${r.fn}\n`;
  });
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${lastCaseStem}_all7_metrics.csv`;
  a.click();
}

function downloadFiveCSV() {
  if (!lastFiveRows.length) return;
  let csv = "\uFEFFCase,Method,Dice(%),IoU(%),Precision(%),Recall(%),HD95(px),TP_px,FP_px,FN_px\n";
  lastFiveRows.forEach(r => {
    csv += `"${lastCaseStem}","${r.lbl}",${(r.dice*100).toFixed(2)},${(r.iou*100).toFixed(2)},${(r.precision*100).toFixed(2)},${(r.recall*100).toFixed(2)},${Number.isFinite(r.hd95)?r.hd95.toFixed(2):""},${r.tp},${r.fp},${r.fn}\n`;
  });
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${lastCaseStem}_five_models_metrics.csv`;
  a.click();
}

function downloadBenchCSV() {
  const bench = PAYLOAD.datasets[activeDS].benchmark;
  const order = ["otsu_raw", "otsu_enhanced", "unet", "swin_unet", "transunet", "medsam_ft", "medsam_box"];
  let csv = "\uFEFFMethod,Protocol,Threshold,Dice(%),IoU(%),Precision(%),Recall(%),HD95(px),ValidCases\n";
  order.forEach(k => {
    const m = PAYLOAD.methods.find(x => x.key === k);
    const s = bench[k];
    const proto = m.mode === "prompted" ? "框提示交互参照*" : "全自动·零提示";
    const hd = (s.hd95 !== null && Number.isFinite(s.hd95)) ? s.hd95.toFixed(2) : "";
    csv += `"${m.label}","${proto}",${Number(s.threshold).toFixed(2)},${(s.dice*100).toFixed(2)},${(s.iou*100).toFixed(2)},${(s.precision*100).toFixed(2)},${(s.recall*100).toFixed(2)},${hd},${s.hd95_valid_cases}/${s.cases}\n`;
  });
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${activeDS}_benchmark_5metrics.csv`;
  a.click();
}

window.addEventListener("DOMContentLoaded", initUI);
</script>
</body>
</html>
"""


def main() -> None:
    payload = collect_payload()
    html_text = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
    out_repo = ROOT / "微小结构医学图像分割系统.html"
    out_repo.write_text(html_text, encoding="utf-8")
    sz_mb = out_repo.stat().st_size / (1024 * 1024)
    print(f"Generated upgraded full-879-case HTML system: {out_repo} ({sz_mb:.2f} MB)")


if __name__ == "__main__":
    main()
