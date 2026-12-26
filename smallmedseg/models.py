from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class UNet(nn.Module):
    """Pure CNN encoder-decoder with skip connections."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base: int = 32):
        super().__init__()
        self.config = dict(
            name="unet",
            in_channels=in_channels,
            out_channels=out_channels,
            base=base,
        )
        self.pool = nn.MaxPool2d(2)
        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)
        self.center = ConvBlock(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = ConvBlock(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)
        self.output = nn.Conv2d(base, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        center = self.center(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(center), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.output(d1)


class TransUNet(nn.Module):
    """Compact CNN-Transformer hybrid (kept for backward compatibility and unit tests)."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base: int = 24, heads: int = 4, depth: int = 2):
        super().__init__()
        self.config = dict(
            name="transunet",
            variant="compact",
            in_channels=in_channels,
            out_channels=out_channels,
            base=base,
            heads=heads,
            depth=depth,
            pretrained=False,
        )
        self.pool = nn.MaxPool2d(2)
        self.enc1, self.enc2 = ConvBlock(in_channels, base), ConvBlock(base, base * 2)
        self.enc3, self.enc4 = ConvBlock(base * 2, base * 4), ConvBlock(base * 4, base * 8)
        width = base * 8
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * 4, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.up3, self.dec3 = nn.ConvTranspose2d(width, base * 4, 2, 2), ConvBlock(base * 8, base * 4)
        self.up2, self.dec2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2), ConvBlock(base * 4, base * 2)
        self.up1, self.dec1 = nn.ConvTranspose2d(base * 2, base, 2, 2), ConvBlock(base * 2, base)
        self.output = nn.Conv2d(base, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b, c, h, w = e4.shape
        tokens = e4.flatten(2).transpose(1, 2)
        e4 = self.transformer(tokens).transpose(1, 2).reshape(b, c, h, w)
        d3 = self.dec3(torch.cat([self.up3(e4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.output(d1)


class ResNetTransUNet(nn.Module):
    """CNN-Transformer Hybrid (ResNet-34 local encoder + 2D-PE Transformer bottleneck + full-res U-Net skip decoder)."""

    def __init__(
        self,
        out_channels: int = 1,
        heads: int = 8,
        depth: int = 2,
        pretrained: bool = True,
        pretrained_norm: bool = True,
    ):
        super().__init__()
        from torchvision.models import ResNet34_Weights, resnet34

        self.pretrained_norm = pretrained_norm
        self.register_buffer("pixel_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.config = dict(
            name="transunet",
            variant="resnet34_hybrid",
            out_channels=out_channels,
            heads=heads,
            depth=depth,
            pretrained=pretrained,
            pretrained_norm=pretrained_norm,
        )

        backbone = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        # Full-resolution detail branch preserves 1-2 px capillaries and nuclei boundaries
        self.full_skip = ConvBlock(3, 32)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # 64, H/2
        self.maxpool = backbone.maxpool
        self.enc1 = backbone.layer1  # 64, H/4
        self.enc2 = backbone.layer2  # 128, H/8
        self.enc3 = backbone.layer3  # 256, H/16

        width = 256
        self.pos_embed = nn.Parameter(torch.zeros(1, width, 16, 16))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth, enable_nested_tensor=False)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = ConvBlock(128 + 128, 128)  # H/8
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = ConvBlock(64 + 64, 64)     # H/4
        self.up1 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.dec1 = ConvBlock(64 + 64, 64)     # H/2
        self.up0 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec0 = ConvBlock(32 + 32, 32)     # H
        self.output = nn.Conv2d(32, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pretrained_norm:
            x_norm = (x - self.pixel_mean) / self.pixel_std
        else:
            x_norm = x
        s0 = self.full_skip(x_norm)               # [B, 32, H, W]
        s1 = self.stem(x_norm)                    # [B, 64, H/2, W/2]
        s2 = self.enc1(self.maxpool(s1))          # [B, 64, H/4, W/4]
        s3 = self.enc2(s2)                        # [B, 128, H/8, W/8]
        feat = self.enc3(s3)                      # [B, 256, H/16, W/16]

        b, c, h, w = feat.shape
        pe = self.pos_embed
        if pe.shape[-2:] != (h, w):
            pe = F.interpolate(pe, size=(h, w), mode="bilinear", align_corners=False)
        tokens = (feat + pe).flatten(2).transpose(1, 2)
        global_feat = self.transformer(tokens).transpose(1, 2).reshape(b, c, h, w)

        d3 = self.dec3(torch.cat([self.up3(global_feat), s3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), s2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), s1], dim=1))
        d0 = self.dec0(torch.cat([self.up0(d1), s0], dim=1))
        return self.output(d0)


def build_model(name: str, pretrained: bool = False, config: dict | None = None) -> nn.Module:
    if config is not None:
        cfg_name = config.get("name", name)
        if cfg_name == "unet":
            return UNet(base=int(config.get("base", 32)))
        if cfg_name == "swin_unet":
            from .swin_unet import SwinUNet
            return SwinUNet(
                embed_dim=int(config.get("embed_dim", 48)),
                depths=tuple(config.get("depths", (2, 2, 2, 2))),
                heads=tuple(config.get("heads", (3, 6, 12, 24))),
                window_size=int(config.get("window_size", 8)),
                pretrained=False,
                pretrained_norm=bool(config.get("pretrained_norm", config.get("pretrained", False))),
            )
        if cfg_name == "transunet":
            if config.get("variant") == "resnet34_hybrid":
                return ResNetTransUNet(
                    heads=int(config.get("heads", 8)),
                    depth=int(config.get("depth", 2)),
                    pretrained=False,
                    pretrained_norm=bool(config.get("pretrained_norm", True)),
                )
            return TransUNet(
                base=int(config.get("base", 24)),
                heads=int(config.get("heads", 4)),
                depth=int(config.get("depth", 2)),
            )

    if name == "unet":
        return UNet(base=48 if pretrained else 32)
    if name == "swin_unet":
        from .swin_unet import SwinUNet
        return SwinUNet(pretrained=pretrained)
    if name == "transunet":
        return ResNetTransUNet(pretrained=True) if pretrained else TransUNet()
    raise ValueError(f"Unknown trainable model: {name}")
