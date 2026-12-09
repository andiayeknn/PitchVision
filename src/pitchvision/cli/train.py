import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, WeightedRandomSampler

from pitchvision.config import PitchVisionConfig
from pitchvision.data.dataset import SoccerEventsDataset
from pitchvision.models.two_stream import TwoStreamActionRecognizer
from pitchvision.training.train import train
from pitchvision.utils import seed_everything


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PitchVision")
    parser.add_argument("--data-dir", type=Path, default=Path("data/soccer_events"))
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/model.pth"))
    parser.add_argument("--epochs", type=int)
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

    train_frame, _ = train_test_split(
        frame,
        test_size=config.validation_fraction,
        stratify=frame["event_category"],
        random_state=config.random_seed,
    )

    train_dataset = SoccerEventsDataset(
        train_frame,
        args.data_dir,
        config.label_map,
        num_frames=config.num_frames,
        stride=config.stride,
        target_size=config.target_size,
        center_offset=config.center_offset,
    )

    labels = [
        config.label_map[str(category)]
        for category in train_frame["event_category"]
    ]
    counts = np.bincount(labels, minlength=len(config.label_map))
    class_weights = np.divide(
        1.0,
        counts,
        out=np.zeros_like(counts, dtype=np.float64),
        where=counts != 0,
    )
    sample_weights = [class_weights[label] for label in labels]
    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    batch_size = args.batch_size or config.batch_size
    num_workers = args.num_workers if args.num_workers is not None else config.num_workers
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
    )

    model = TwoStreamActionRecognizer(
        num_classes=len(config.label_map),
        pretrained_rgb=True,
        dropout=config.dropout,
    )
    train(
        model=model,
        train_loader=train_loader,
        device=device,
        epochs=args.epochs or config.epochs,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        focal_gamma=config.focal_gamma,
        checkpoint_path=args.checkpoint,
        label_map=config.label_map,
    )


if __name__ == "__main__":
    main()
