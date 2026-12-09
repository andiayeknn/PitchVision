import cv2
import numpy as np
import pandas as pd

from pitchvision.data.dataset import SoccerEventsDataset


def test_soccer_dataset_decodes_video(tmp_path) -> None:
    data_dir = tmp_path / "soccer_events"
    video_dir = data_dir / "data"
    video_dir.mkdir(parents=True)
    video_path = video_dir / "sample.mp4"

    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10,
        (224, 224),
    )
    try:
        for value in range(20):
            frame = np.full((224, 224, 3), value * 10, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()

    frame = pd.DataFrame(
        [{"asset_id": "sample.mp4", "event_category": "goal"}]
    )
    dataset = SoccerEventsDataset(
        frame,
        data_dir,
        {"goal": 0, "yellow_card": 1, "red_card": 2},
        num_frames=8,
    )

    rgb, flow, label = dataset[0]

    assert rgb.shape == (8, 3, 224, 224)
    assert flow.shape == (7, 2, 224, 224)
    assert label.item() == 0
