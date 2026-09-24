# Beef Marbling Grade Classifier

ResNet50 transfer-learning project for classifying beef marbling grades from images. It supports model training and live camera inference.

## Project layout

```text
.
├── data/                 # One directory per class (for example: cow_1, cow_1++, cow_3)
├── models/               # Generated model files and class-label metadata (ignored by Git)
├── results/              # Example output image and presentation material
├── src/
│   ├── train.py          # Training entry point
│   └── camera.py         # Live camera inference entry point
├── requirements.txt
└── .gitignore
```

The repository includes one sample image per class because the original full dataset is large. Place the complete dataset under `data/`, preserving the class-directory structure.

## Setup

```bash
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

## Train

```bash
python src/train.py --data-dir data --output models/cow_marbling_resnet.keras
```

Useful options:

```bash
python src/train.py --epochs 30 --batch-size 16 --validation-split 0.2
python src/train.py --weights none
```

Training writes a matching `*.labels.json` file. Keep it with the model: camera inference uses it to show the correct grade.

## Run live camera inference

```bash
python src/camera.py --model models/cow_marbling_resnet.keras
```

Press `q` in the camera window to quit. Use `--camera-index 1` when needed.

## Notes

- The bright-region contour is a simple meat-area heuristic; tune `--brightness-threshold` and `--min-area` for your lighting.
- Generated models are ignored by Git because they can be large.
