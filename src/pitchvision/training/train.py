from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .loss import FocalLoss


def train(
    model: torch.nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    focal_gamma: float,
    checkpoint_path: str | Path,
    label_map: dict[str, int],
) -> dict[str, float]:
    criterion = FocalLoss(gamma=focal_gamma)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
    )

    model.to(device)
    final_accuracy = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for rgb, flow, labels in train_loader:
            rgb = rgb.to(device)
            flow = flow.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(rgb, flow)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        scheduler.step()
        final_accuracy = correct / total if total else 0.0
        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"- Loss: {running_loss / total:.4f} "
            f"- Train Acc: {final_accuracy * 100:.2f}%"
        )

    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "label_map": label_map,
            "num_classes": len(label_map),
            "architecture": "Two-Stream ResNet18 + Temporal MHA",
        },
        checkpoint,
    )
    print(f"Saved checkpoint to {checkpoint}")
    return {"train_accuracy": final_accuracy}
