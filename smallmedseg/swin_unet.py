"""Convolution-free Swin-Unet binary segmenter (supports Swin-T pretrained encoder transfer).

Architecture reference: Cao et al., Swin-Unet, arXiv:2105.05537.
All spatial patch projections use pure linear layers (0 Conv2d modules).
When pretrained=True, encoder weights are transferred from torchvision's ImageNet-1K Swin-T
by permuting the 4x4 patch projection kernel into an equivalent Linear(48, 96) matrix and
bicubically adapting 7x7 relative position bias tables to 8x8 windows.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.swin_transformer import SwinTransformerBlock


class PatchEmbedding(nn.Module):
    def __init__(self, channels: int, dim: int, patch: int = 4):
        super().__init__()
        self.patch = patch
        self.projection = nn.Linear(channels * patch * patch, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = self.patch
        tokens = x.reshape(b, c, h // p, p, w // p, p)
        tokens = tokens.permute(0, 2, 4, 3, 5, 1).reshape(b, h // p, w // p, p * p * c)
        return self.norm(self.projection(tokens))


class PatchMerging(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], dim=-1)
        return self.reduction(self.norm(x))


class PatchExpansion(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, scale: int = 2):
        super().__init__()
        self.scale, self.out_dim = scale, out_dim
        self.expansion = nn.Linear(in_dim, scale * scale * out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, _ = x.shape
        s, c = self.scale, self.out_dim
        x = self.expansion(x).reshape(b, h, w, s, s, c)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, h * s, w * s, c)
        return self.norm(x)


def _resize_rel_pos_bias(table: torch.Tensor, target_len: int) -> torch.Tensor:
    if table.shape[0] == target_len:
        return table
    src_size = int(round(table.shape[0] ** 0.5))
    dst_size = int(round(target_len ** 0.5))
    heads = table.shape[1]
    grid = table.t().reshape(1, heads, src_size, src_size)
    resized = F.interpolate(grid, size=(dst_size, dst_size), mode="bicubic", align_corners=True)
    return resized.reshape(heads, target_len).t().contiguous()


class SwinUNet(nn.Module):
    """4-stage pure Swin encoder + symmetric token decoder, linear patch operations only (0 Conv layers)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        embed_dim: int = 48,
        depths: tuple[int, ...] = (2, 2, 2, 2),
        heads: tuple[int, ...] = (3, 6, 12, 24),
        window_size: int = 8,
        pretrained: bool = False,
        pretrained_norm: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        if pretrained:
            embed_dim = 96
            depths = (2, 2, 6, 2)
            heads = (3, 6, 12, 24)
            pretrained_norm = True
        self.pretrained_norm = pretrained_norm
        self.register_buffer("pixel_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

        self.config = dict(
            name="swin_unet",
            version=2,
            in_channels=in_channels,
            out_channels=out_channels,
            embed_dim=embed_dim,
            depths=list(depths),
            heads=list(heads),
            window_size=window_size,
            patch_size=4,
            mlp_ratio=4,
            pretrained=pretrained,
            pretrained_norm=pretrained_norm,
            convolution_free=True,
        )
        dims = [embed_dim * 2**i for i in range(4)]
        dec_depths = (2, 2, 2)

        def enc_stage(i: int) -> nn.Sequential:
            return nn.Sequential(*[
                SwinTransformerBlock(
                    dims[i],
                    heads[i],
                    [window_size, window_size],
                    [0, 0] if j % 2 == 0 else [window_size // 2, window_size // 2],
                    mlp_ratio=4.0,
                    dropout=dropout,
                    attention_dropout=dropout,
                    stochastic_depth_prob=0.1 * (j / max(depths[i] - 1, 1)) if pretrained else 0.0,
                )
                for j in range(depths[i])
            ])

        def dec_stage(i: int) -> nn.Sequential:
            return nn.Sequential(*[
                SwinTransformerBlock(
                    dims[i],
                    heads[i],
                    [window_size, window_size],
                    [0, 0] if j % 2 == 0 else [window_size // 2, window_size // 2],
                    mlp_ratio=4.0,
                    dropout=dropout,
                    attention_dropout=dropout,
                    stochastic_depth_prob=0.0,
                )
                for j in range(dec_depths[i])
            ])

        self.embedding = PatchEmbedding(in_channels, embed_dim)
        self.encoder = nn.ModuleList([enc_stage(i) for i in range(4)])
        self.merging = nn.ModuleList([PatchMerging(dims[i]) for i in range(3)])
        self.expansion = nn.ModuleList([PatchExpansion(dims[i + 1], dims[i]) for i in reversed(range(3))])
        self.skip_fusion = nn.ModuleList([nn.Linear(2 * dims[i], dims[i]) for i in reversed(range(3))])
        self.decoder = nn.ModuleList([dec_stage(i) for i in reversed(range(3))])
        self.final_expansion = PatchExpansion(embed_dim, embed_dim, 4)
        self.output = nn.Linear(embed_dim, out_channels)
        self.apply(self._init_weights)
        if pretrained:
            self._load_imagenet_swin_t()

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    @torch.no_grad()
    def _load_imagenet_swin_t(self) -> None:
        from torchvision.models import Swin_T_Weights, swin_t

        src = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
        # 1. Exact Conv2d(3, 96, 4, 4) -> Linear(48, 96) weight equivalence (zero Conv2d layers retained)
        conv = src.features[0][0]
        norm = src.features[0][2]
        self.embedding.projection.weight.copy_(conv.weight.permute(0, 2, 3, 1).reshape(96, 48))
        if conv.bias is not None and self.embedding.projection.bias is not None:
            self.embedding.projection.bias.copy_(conv.bias)
        self.embedding.norm.load_state_dict(norm.state_dict())

        # 2. Encoder stages (features 1, 3, 5, 7) & PatchMerging (features 2, 4, 6)
        stage_indices = (1, 3, 5, 7)
        merge_indices = (2, 4, 6)
        for stage_idx, feat_idx in enumerate(stage_indices):
            src_stage = src.features[feat_idx]
            dst_stage = self.encoder[stage_idx]
            for src_blk, dst_blk in zip(src_stage, dst_stage):
                sd = src_blk.state_dict()
                target_len = dst_blk.attn.relative_position_bias_table.shape[0]
                sd["attn.relative_position_bias_table"] = _resize_rel_pos_bias(
                    sd["attn.relative_position_bias_table"], target_len
                )
                sd["attn.relative_position_index"] = dst_blk.attn.relative_position_index
                dst_blk.load_state_dict(sd, strict=True)

        for merge_idx, feat_idx in enumerate(merge_indices):
            self.merging[merge_idx].load_state_dict(src.features[feat_idx].state_dict(), strict=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[-2] % 32 or x.shape[-1] % 32:
            raise ValueError("SwinUNet expects BCHW with height and width divisible by 32")
        if self.pretrained_norm:
            x = (x - self.pixel_mean) / self.pixel_std
        x = self.embedding(x)
        skips = []
        for i, encoder in enumerate(self.encoder):
            x = encoder(x)
            if i < 3:
                skips.append(x)
                x = self.merging[i](x)
        for up, fuse, decoder, skip in zip(self.expansion, self.skip_fusion, self.decoder, reversed(skips)):
            x = decoder(fuse(torch.cat([up(x), skip], dim=-1)))
        return self.output(self.final_expansion(x)).permute(0, 3, 1, 2).contiguous()
