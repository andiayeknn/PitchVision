from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PitchVisionConfig:
    label_map: dict[str, int] | None = None
    num_frames: int = 8
    stride: int = 2
    target_size: tuple[int, int] = (224, 224)
    center_offset: float = 0.35
    batch_size: int = 8
    num_workers: int = 2
    epochs: int = 10
    learning_rate: float = 1e-4
    weight_decay: float = 1e-3
    focal_gamma: float = 2.0
    dropout: float = 0.4
    validation_fraction: float = 0.2
    random_seed: int = 42

    def __post_init__(self) -> None:
        if self.label_map is None:
            object.__setattr__(
                self,
                "label_map",
                {"goal": 0, "yellow_card": 1, "red_card": 2},
            )

    @property
    def class_names(self) -> tuple[str, ...]:
        assert self.label_map is not None
        return tuple(sorted(self.label_map, key=self.label_map.get))
