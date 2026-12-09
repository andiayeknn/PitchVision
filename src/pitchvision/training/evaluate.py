from collections.abc import Iterable

import torch
from torch.utils.data import DataLoader


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[int], list[int], float]:
    model.eval()
    predictions: list[int] = []
    targets: list[int] = []
    correct = 0
    total = 0

    with torch.no_grad():
        for rgb, flow, labels in loader:
            rgb = rgb.to(device)
            flow = flow.to(device)
            labels = labels.to(device)
            logits, _ = model(rgb, flow)
            predicted = logits.argmax(dim=1)
            predictions.extend(predicted.cpu().tolist())
            targets.extend(labels.cpu().tolist())
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total if total else 0.0
    return predictions, targets, accuracy
