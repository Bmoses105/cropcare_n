# CropCare NG — CNN Training Module

This module builds, trains, and evaluates the Convolutional Neural Network (CNN) for early crop disease detection across **Cassava**, **Maize**, and **Tomato** (`224 × 224` RGB leaf images normalized to `[0, 1]`).

## Expected Dataset Layout

Organize your labelled leaf images into `train`, `val`, and `test` splits with matching class subfolders:

```text
dataset/
├── train/
│   ├── Cassava Mosaic Disease (CMD)/
│   ├── Cassava Brown Streak Disease (CBSD)/
│   ├── Healthy Cassava/
│   ├── Southern Maize Rust/
│   ├── Northern Corn Leaf Blight/
│   ├── Healthy Maize/
│   ├── Tomato Early Blight/
│   ├── Tomato Late Blight/
│   └── Healthy Tomato/
├── val/
│   └── ...
└── test/
    └── ...
```

## Run Training (50 Epochs)

```bash
python cropcare_training/train_cnn.py --dataset-dir dataset --epochs 50 --batch-size 32 --backbone mobilenet_v2
```

To train the scratch 2D CNN architecture instead of the transfer-learning backbone:

```bash
python cropcare_training/train_cnn.py --dataset-dir dataset --epochs 50 --batch-size 32 --backbone custom_cnn
```

## Outputs

- `cropcare_training/artifacts/crop_disease_model.h5` — Ready to copy into `ml_models/crop_disease_model.h5` for the Django application.
- `cropcare_training/artifacts/evaluation_metrics.json` — Precision, recall, F1-score, 9×9 confusion matrix, and epoch history.
- `cropcare_training/artifacts/classification_report.txt` — Human-readable test evaluation report.
