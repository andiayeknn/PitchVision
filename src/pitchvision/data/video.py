from pathlib import Path

import cv2
import numpy as np


def compute_dense_optical_flow(
    previous_gray: np.ndarray,
    current_gray: np.ndarray,
) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(
        previous_gray,
        current_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )


def extract_video_streams(
    video_path: str | Path,
    num_frames: int = 8,
    stride: int = 2,
    target_size: tuple[int, int] = (224, 224),
    center_offset: float = 0.35,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return None, None

    window_span = num_frames * stride
    start_frame = max(0, int(total_frames * center_offset) - window_span // 2)
    if start_frame + window_span >= total_frames:
        start_frame = max(0, total_frames - window_span - 1)

    frame_indices = [start_frame + index * stride for index in range(num_frames)]
    rgb_frames: list[np.ndarray] = []
    target_index = 0
    current_index = frame_indices[0]
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_indices[0])

    while cap.isOpened() and target_index < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if current_index == frame_indices[target_index]:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frames.append(cv2.resize(rgb, target_size))
            target_index += 1
        current_index += 1
    cap.release()

    if not rgb_frames:
        return None, None

    while len(rgb_frames) < num_frames:
        rgb_frames.append(rgb_frames[-1].copy())

    flows: list[np.ndarray] = []
    for previous, current in zip(rgb_frames[:-1], rgb_frames[1:]):
        previous_gray = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
        current_gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
        flows.append(compute_dense_optical_flow(previous_gray, current_gray))

    return np.asarray(rgb_frames), np.asarray(flows, dtype=np.float32)
