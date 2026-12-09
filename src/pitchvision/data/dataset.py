from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .video import extract_video_streams


class SoccerEventsDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        data_dir: str | Path,
        label_map: dict[str, int],
        num_frames: int = 8,
        stride: int = 2,
        target_size: tuple[int, int] = (224, 224),
        center_offset: float = 0.35,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.label_map = label_map
        self.num_frames = num_frames
        self.stride = stride
        self.target_size = target_size
        self.center_offset = center_offset

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.frame.iloc[index]
        asset_id = str(row["asset_id"])
        if not asset_id.lower().endswith(".mp4"):
            asset_id = f"{asset_id}.mp4"

        video_path = self.data_dir / "data" / asset_id
        rgb, flow = extract_video_streams(
            video_path,
            num_frames=self.num_frames,
            stride=self.stride,
            target_size=self.target_size,
            center_offset=self.center_offset,
        )

        if rgb is None or flow is None:
            rgb = np.zeros(
                (self.num_frames, *self.target_size, 3),
                dtype=np.uint8,
            )
            flow = np.zeros(
                (self.num_frames - 1, *self.target_size, 2),
                dtype=np.float32,
            )

        rgb_tensor = (
            torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div(255.0)
        )
        flow_tensor = torch.from_numpy(flow).permute(0, 3, 1, 2).float()
        label = torch.tensor(
            self.label_map[str(row["event_category"])],
            dtype=torch.long,
        )
        return rgb_tensor, flow_tensor, label
