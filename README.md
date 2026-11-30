# Firearm Detection with YOLOv11

Real-time firearm detection in images and video streams, trained from scratch for a final-year engineering project.

**Results:** mAP@50 **95.6%** · precision **93.3%** · recall **90.2%**

[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97-Live_Demo-yellow)](https://huggingface.co/spaces/Marcelhod/fire-arm-detection-FYP)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Dataset-20BEFF)](https://www.kaggle.com/datasets/marcelhod/fire-aug)

## Overview

Security cameras generate footage faster than any operator can watch it. This project trains a single-stage detector to flag firearms in frames from CCTV, movies and still images, covering four classes: **gun, knife, rifle, shotgun**.

| Item | Value |
|---|---|
| Model | YOLOv11 (Ultralytics) |
| Input size | 640 × 640 |
| Epochs | 100 |
| Batch size | 16 |
| Train / Validation / Test | 14,184 / 1,285 / 1,137 images |
| Augmentation | Roboflow pipeline + per-batch transforms |
| mAP@50 | 95.6% |
| Precision | 93.3% |
| Recall | 90.2% |

### Per-class precision

| Class | Precision |
|---|---|
| Shotgun | 0.983 |
| Gun | 0.977 |
| Knife | 0.950 |
| Rifle | 0.913 |

The best F1 score is **0.92 at a confidence threshold of 0.464**, which is the operating point used in the demo.

## Running the demo

The Docker-free way — the model is hosted on Hugging Face:

[**huggingface.co/spaces/Marcelhod/fire-arm-detection-FYP**](https://huggingface.co/spaces/Marcelhod/fire-arm-detection-FYP)

Locally:

```bash
pip install -r requirements.txt
# weights: either commit best-det.pt (5.3 MB) or fetch it from the Space
curl -L -o best-det.pt https://huggingface.co/spaces/Marcelhod/fire-arm-detection-FYP/resolve/main/best-det.pt

python demo.py --source path/to/image.jpg --save out.jpg
python demo.py --source path/to/clip.mp4 --save out.mp4 --conf 0.5
```

## Dataset

Published on Kaggle: [marcelhod/fire-aug](https://www.kaggle.com/datasets/marcelhod/fire-aug)

It combines public firearm imagery with CCTV frames and movie stills, then expands to 16,606 annotated images through augmentation. Class imbalance and inter-class similarity between rifles and shotguns are the main sources of error.

## Training

Training ran on Google Colab, starting from `yolo11n.pt`. `training_phase.py` is the notebook export used for the run — it contains Colab shell commands (`!yolo …`, `%cd`), so run it as a notebook, not as a plain script.

```bash
yolo train model=yolo11n.pt data=google_colab_config.yaml epochs=100 imgsz=640 batch=16
```

The dataset configuration (`google_colab_config.yaml`) points at the extracted Kaggle archive and is not committed, since paths are machine-specific.

## Known limitations

- **Rifle vs. shotgun confusion.** The classes share silhouettes at small scales; the model occasionally swaps them. Fixing this needs more distinguishable examples and better inter-class boundaries, not more epochs.
- **Small objects.** Pistols occupy few pixels in CCTV frames; recall drops when they are partially occluded.
- **Domain shift.** Performance on synthetic or adversarial imagery is untested.
- **CPU inference is slow.** The live demo runs on CPU hardware, so video processing is far below real time; the reported FPS figures for YOLOv11 assume a GPU.

## Project context

Final-year project for the Master of Engineering in Computer & Telecommunications Engineering at Lebanese University, supervised by Dr. Hayat Nasser and defended in September 2025.

## License

MIT. The dataset is published separately under the terms listed on its Kaggle page.
