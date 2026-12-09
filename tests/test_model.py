import torch

from pitchvision.models.two_stream import TemporalAttention, TwoStreamActionRecognizer


def test_temporal_attention_returns_pooled_features() -> None:
    attention = TemporalAttention(feature_dim=512, num_heads=4)
    features = torch.randn(2, 8, 512)

    pooled, weights = attention(features)

    assert pooled.shape == (2, 512)
    assert weights.shape == (2, 8, 8)


def test_two_stream_forward_without_pretrained_weights() -> None:
    model = TwoStreamActionRecognizer(
        num_classes=3,
        pretrained_rgb=False,
        dropout=0.4,
    )
    rgb = torch.randn(2, 8, 3, 224, 224)
    flow = torch.randn(2, 7, 2, 224, 224)

    logits, attention = model(rgb, flow)

    assert logits.shape == (2, 3)
    assert attention.shape == (2, 8, 8)
