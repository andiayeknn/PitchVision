import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from pitchvision.config import PitchVisionConfig
from pitchvision.data.dataset import SoccerEventsDataset
from pitchvision.models.two_stream import TwoStreamActionRecognizer
from pitchvision.training.evaluate import evaluate
from pitchvision.utils import seed_everything


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a PitchVision checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/soccer_events"))
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = PitchVisionConfig()
    assert config.label_map is not None
    seed_everything(config.random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metadata = args.metadata or args.data_dir / "metadata.csv"
    frame = pd.read_csv(metadata)
    _, validation_frame = train_test_split(
        frame,
        test_size=config.validation_fraction,
        stratify=frame["event_category"],
        random_state=config.random_seed,
    )

    dataset = SoccerEventsDataset(
        validation_frame,
        args.data_dir,
        config.label_map,
        num_frames=config.num_frames,
        stride=config.stride,
        target_size=config.target_size,
        center_offset=config.center_offset,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size or config.batch_size,
        shuffle=False,
        num_workers=args.num_workers if args.num_workers is not None else config.num_workers,
    )

    model = TwoStreamActionRecognizer(
        num_classes=len(config.label_map),
        pretrained_rgb=False,
        dropout=config.dropout,
    )
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    predictions, targets, accuracy = evaluate(model, loader, device)
    print(f"Validation accuracy: {accuracy * 100:.2f}%")
    print(
        classification_report(
            targets,
            predictions,
            target_names=list(config.class_names),
            zero_division=0,
        )
    )
    print("Confusion matrix:")
    print(confusion_matrix(targets, predictions))


if __name__ == "__main__":
    main()
