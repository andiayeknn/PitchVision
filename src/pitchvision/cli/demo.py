import argparse
from pathlib import Path

import torch

from pitchvision.config import PitchVisionConfig
from pitchvision.data.video import extract_video_streams
from pitchvision.models.two_stream import TwoStreamActionRecognizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run PitchVision on an MP4 clip")
    parser.add_argument("video", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.video.is_file():
        raise SystemExit(f"Video not found: {args.video}")

    config = PitchVisionConfig()
    assert config.label_map is not None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TwoStreamActionRecognizer(
        num_classes=len(config.label_map),
        pretrained_rgb=False,
        dropout=config.dropout,
    )
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    rgb, flow = extract_video_streams(
        args.video,
        num_frames=config.num_frames,
        stride=config.stride,
        target_size=config.target_size,
        center_offset=config.center_offset,
    )
    if rgb is None or flow is None:
        raise SystemExit(f"Could not decode video: {args.video}")

    rgb_tensor = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div(255.0).unsqueeze(0)
    flow_tensor = torch.from_numpy(flow).permute(0, 3, 1, 2).float().unsqueeze(0)
    with torch.no_grad():
        logits, _ = model(
            rgb_tensor.to(device),
            flow_tensor.to(device),
        )
        probabilities = logits.softmax(dim=1).cpu().squeeze(0)

    for class_name, probability in zip(config.class_names, probabilities.tolist()):
        print(f"{class_name}: {probability:.4f}")


if __name__ == "__main__":
    main()
