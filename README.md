# PitchVision

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andiayeknn/PitchVision/blob/main/PitchVision.ipynb)

PitchVision is a PyTorch and OpenCV video-classification pipeline for soccer events:
`goal`, `yellow_card`, and `red_card`.

The model combines an RGB ResNet-18 spatial stream with a modified 2-channel
ResNet-18 motion stream, Gunnar Farnebäck dense optical flow, temporal
multi-head self-attention, focal loss, and inverse-frequency sampling.

## Repository layout

- `src/pitchvision/` - reusable configuration, data, model, and training code
- `scripts/` - direct shell-friendly entry points
- `tests/` - focused model and dataset tests
- `PitchVision.ipynb` - short Colab tutorial
- `sample_test_clips/` - sample clips for inference
- `two_stream_soccer_model.pth` - released model checkpoint
- `Two-Stream Spatio-Temporal Soccer Event Recognition — Final Technical Report.pdf`

## Recorded validation results

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| goal | 0.83 | 0.75 | 0.79 | 20 |
| yellow_card | 0.67 | 0.80 | 0.73 | 20 |
| red_card | 0.83 | 0.71 | 0.77 | 14 |
| Overall accuracy / macro-F1 | - | - | 0.76 | 54 |

## Local setup

Python 3.10 or newer is required.

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

For a Colab runtime, open `PitchVision.ipynb`, enable a T4 GPU, and install the
package with:

```python
%pip install -e .
```

## Dataset layout

Place a downloaded dataset in `data/soccer_events/`:

```text
data/soccer_events/
  metadata.csv
  data/
    <asset_id>.mp4
```

`metadata.csv` must contain `asset_id` and `event_category` columns.
The original Hugging Face dataset is
[infactory-ai/soccer-events](https://huggingface.co/datasets/infactory-ai/soccer-events).

Keep API credentials outside the repository. If a Kaggle credential is needed,
store `kaggle.json` through Kaggle or your environment's secure secret mechanism,
never in Git.

## Commands

Train and save a checkpoint:

```powershell
python scripts/train.py --data-dir data/soccer_events --checkpoint checkpoints/model.pth
```

Evaluate a checkpoint:

```powershell
python scripts/evaluate.py --checkpoint checkpoints/model.pth --data-dir data/soccer_events
```

Run inference on one clip:

```powershell
python scripts/demo.py sample_test_clips/goal_10bb736c-2b80-45cc-af1b-8bed965de0e0.mp4 --checkpoint two_stream_soccer_model.pth
```

The same commands are available as installed entry points:

```text
pitchvision-train
pitchvision-evaluate
pitchvision-demo
```

## Testing

```powershell
python -m pytest
```

## Model artifact

The default checkpoint is `two_stream_soccer_model.pth`. Checkpoints include
model weights, the label map, class count, and architecture metadata. Use
model inference for demonstration rather than assuming the reported metrics
apply to every new league or video source.
