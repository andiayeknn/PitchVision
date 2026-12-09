# PitchVision — Two-Stream Spatio-Temporal Soccer Event Recognition

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andiayeknn/PitchVision/blob/main/PitchVision.ipynb)
PitchVision is a PyTorch + OpenCV video action recognition pipeline that classifies broadcast soccer clips into **`goal`**, **`yellow_card`**, and **`red_card`**. It combines a **3-channel RGB ResNet-18** spatial stream with a **2-channel Farneback Dense Optical Flow ResNet-18** (`Conv2d(2, 64)`) motion stream, fused via **Temporal Multi-Head Self-Attention** and trained with **Focal Loss ($\gamma = 2.0$)** and inverse-frequency **`WeightedRandomSampler`**.

---

## Repository Contents

- `PitchVision.ipynb` — End-to-end Google Colab notebook (data ingestion, optical flow extraction, model training, evaluation, ablation, and checkpoint saving).
- `Two-Stream Spatio-Temporal Soccer Event Recognition — Final Technical Report.pdf` — Full technical report covering architecture, failure analysis, and experimental results.
- `README.md` — Setup and evaluation instructions.

---

## Model & Dataset Overview

| Component                | Details                                                                                                                                                                                                                                                                                                                                                                                                                  |
| :----------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Spatial Stream**       | Pre-trained ResNet-18 (`ResNet18_Weights.DEFAULT`) on 8 sampled RGB frames (`224x224`, stride `2`, centered at `offset=0.35`)                                                                                                                                                                                                                                                                                            |
| **Motion Stream**        | Modified ResNet-18 (`Conv2d(2, 64)`) on 7 Gunner Farneback dense optical flow fields `(dx, dy)`                                                                                                                                                                                                                                                                                                                          |
| **Temporal Aggregation** | 4-head `TemporalAttention` (`nn.MultiheadAttention` + residual `LayerNorm` + temporal mean pooling) per stream                                                                                                                                                                                                                                                                                                           |
| **Fusion & Classifier**  | Late concatenation (`1024`-d) $\to$ `Linear(1024, 256)` $\to$ `ReLU` $\to$ `Dropout(0.4)` $\to$ `Linear(256, 3)`                                                                                                                                                                                                                                                                                                         |
| **Datasets**             | [`infactory-ai/soccer-events`](https://huggingface.co/datasets/infactory-ai/soccer-events) (211 Serie A clips: 100 `goal`, 100 `yellow_card`, 11 `red_card`) + [`itarek898/football-match-actions-video-dataset`](https://www.kaggle.com/datasets/itarek898/football-match-actions-video-dataset) (58 `Red Card` clips) = **269 total clips** (215 train / 54 validation, stratified 80/20 split with `random_state=42`) |

### Recorded Validation Results (54 Unseen Clips)

| Class                           | Precision | Recall |     F1-Score     | Support |
| :------------------------------ | :-------: | :----: | :--------------: | :-----: |
| `goal`                          |   0.83    |  0.75  |       0.79       |   20    |
| `yellow_card`                   |   0.67    |  0.80  |       0.73       |   20    |
| `red_card`                      |   0.83    |  0.71  |       0.77       |   14    |
| **Overall Accuracy / Macro-F1** |     —     |   —    | **0.76 (76.0%)** | **54**  |

---

## Environment Setup

### Option A: Google Colab (Recommended)

`PitchVision.ipynb` was built and tested on a **Google Colab NVIDIA T4 GPU (15.64 GB VRAM)**.

1. Click the **Open In Colab** badge above (or upload `PitchVision.ipynb` to Google Colab).
2. Enable GPU acceleration: **Runtime $\to$ Change runtime type $\to$ T4 GPU**.
3. Prepare your **Kaggle API credentials** (`kaggle.json`) to download the extra `Red Card` clips:
   - Log into [kaggle.com](https://www.kaggle.com/) $\to$ Profile $\to$ **Settings** $\to$ **API** $\to$ **Create New Token** (downloads `kaggle.json`).
4. _(Optional)_ To evaluate from a pre-saved checkpoint without retraining, ensure `two_stream_soccer_unified_final.pth` (or `two_stream_soccer_model.pth`) is placed in the root of your Google Drive (`/content/drive/MyDrive/`).
