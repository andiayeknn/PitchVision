import torch
import torch.nn as nn
from torchvision import models


class TemporalAttention(nn.Module):
    def __init__(self, feature_dim: int = 512, num_heads: int = 4) -> None:
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(feature_dim)

    def forward(
        self,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_output, attn_weights = self.mha(features, features, features)
        normalized = self.norm(features + attn_output)
        return normalized.mean(dim=1), attn_weights


class TwoStreamActionRecognizer(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        pretrained_rgb: bool = True,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()

        weights = models.ResNet18_Weights.DEFAULT if pretrained_rgb else None
        resnet_rgb = models.resnet18(weights=weights)
        self.rgb_backbone = nn.Sequential(*list(resnet_rgb.children())[:-1])

        resnet_flow = models.resnet18(weights=None)
        resnet_flow.conv1 = nn.Conv2d(
            2,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.flow_backbone = nn.Sequential(*list(resnet_flow.children())[:-1])

        self.rgb_temporal = TemporalAttention(feature_dim=512)
        self.flow_temporal = TemporalAttention(feature_dim=512)
        self.classifier = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(
        self,
        rgb_sequence: torch.Tensor,
        flow_sequence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, rgb_frames, rgb_channels, height, width = rgb_sequence.shape
        _, flow_frames, flow_channels, _, _ = flow_sequence.shape

        rgb_flat = rgb_sequence.reshape(
            batch * rgb_frames,
            rgb_channels,
            height,
            width,
        )
        rgb_features = self.rgb_backbone(rgb_flat).reshape(
            batch,
            rgb_frames,
            512,
        )
        rgb_pooled, rgb_attention = self.rgb_temporal(rgb_features)

        flow_flat = flow_sequence.reshape(
            batch * flow_frames,
            flow_channels,
            height,
            width,
        )
        flow_features = self.flow_backbone(flow_flat).reshape(
            batch,
            flow_frames,
            512,
        )
        flow_pooled, _ = self.flow_temporal(flow_features)

        fused = torch.cat([rgb_pooled, flow_pooled], dim=1)
        return self.classifier(fused), rgb_attention
