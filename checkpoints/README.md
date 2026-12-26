# 模型权重文件放置说明 (`checkpoints/`)

由于训练完成的深度网络与大模型权重单文件体积在 `15.5 MB ~ 358 MB` 之间（总计约 `1.3 GB`），超出 GitHub 常规代码仓库单文件体积限制，仓库通过 `.gitignore` 忽略二进制权重文件。

- **无权重开箱即测**：克隆本仓库后，无需下载大权重文件即可直接运行 `streamlit run app.py`（基于内置 `sample_data/` 体验传统全局 Otsu 与分模态预处理改进版 Otsu 实时分割、误差诊断与 5 项指标评测）并通过全部自动化单元测试。
- **完整深度模型推理**：将本地训练生成的权重放回以下对应路径即可解锁全部 7 种配置实时 GPU 推理：

| 数据集任务 | 模型权重路径 | 验证集锁定最优超参数 `(lr, Ep*, τ*)` |
|---|---|---|
| 第一组 `MoNuSeg` | `checkpoints/monuseg_unet.pt` / `monuseg_swin_unet.pt` / `monuseg_transunet.pt` | U-Net `(8e-4, Ep34, τ*0.50)` / Swin-Unet `(3e-4, Ep25, τ*0.50)` / TransUNet `(4e-4, Ep13, τ*0.40)` |
| 第二组 `DRIVE / CHASE_DB1` | `checkpoints/drive_unet.pt` / `drive_swin_unet.pt` / `drive_transunet.pt` | U-Net `(8e-4, Ep35, τ*0.65)` / Swin-Unet `(3e-4, Ep12, τ*0.50)` / TransUNet `(4e-4, Ep13, τ*0.70)` |
| 第三组 `BUSI` | `checkpoints/busi_unet.pt` / `busi_swin_unet.pt` / `busi_transunet.pt` | U-Net `(8e-4, Ep36, τ*0.30)` / Swin-Unet `(3e-4, Ep40, τ*0.65)` / TransUNet `(4e-4, Ep42, τ*0.65)` |
| `MedSAM` 基础与微调解码器 | `checkpoints/medsam_vit_b.pth` 及 `outputs/medsam_finetuned/<dataset>/best.pth` | 仅微调 `4.3%` 掩膜解码器：`MoNuSeg (Ep18, τ*0.40)` / `DRIVE (Ep30, τ*0.50)` / `BUSI (Ep21, τ*0.40)` |
