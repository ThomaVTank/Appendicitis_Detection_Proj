# Pediatric Appendicitis Detection — CNN Classifier

A deep learning pipeline for binary classification of pediatric appendicitis from abdominal ultrasound images, using a fine-tuned ResNet50 backbone with transfer learning.

> **Branched from:** [pyrjjvm/appendicitsCNN](https://github.com/pyrjjvm/appendicitsCNN)  
> Original work by [@pyrjjvm](https://github.com/pyrjjvm)

---

## Overview

This project trains a convolutional neural network to classify whether a pediatric patient has appendicitis based on ultrasound images. It uses the publicly available **Regensburg Pediatric Appendicitis Dataset** and achieves classification with ROC-AUC evaluation and Grad-CAM explainability.

**Key features:**
- ResNet50 with frozen early layers; fine-tuned on `layer3` and `layer4`
- Custom classification head with dropout regularization
- Balanced dataset sampling to handle class imbalance (1218 positive vs 266 negative)
- Artifact removal via tensor slicing (crops sonographer UI overlays)
- Grad-CAM heatmap visualization with bounding box localization
- Youden's J Statistic for optimal decision threshold selection

---

## Dataset

**Regensburg Pediatric Appendicitis Dataset**  
Source: [Zenodo — Record 7669442](https://zenodo.org/records/7669442)  
Approved by institutional ethics review (reference nos. 18-1063-101).

| File | Description |
|------|-------------|
| `app_data.xlsx` | Patient metadata (58 columns: demographics, diagnosis, clinical findings) |
| `US_Pictures/` | Ultrasound images in `.bmp` format, named by patient ID |

The notebooks auto-download both files from Zenodo on first run — no manual setup required.

---

## Notebooks

| Notebook | Description |
|----------|-------------|
| `pedAppendicitis.ipynb` | Original version — hardcoded local paths, CSV data loading |
| `pedAppendicitis_2.ipynb` | Improved version — auto-download script, Excel data, Grad-CAM with bounding box |
| `pedAppendicitis_3.ipynb` | Clean branch — bug fixes, separated probability tracking for AUC, removed dead code |

**Recommended starting point:** `pedAppendicitis_3.ipynb`

---

## Model Architecture

```
ResNet50 (ImageNet pretrained)
  └── layer1, layer2  →  frozen
  └── layer3, layer4  →  fine-tuned
  └── fc              →  AppendicitisClassificationHead
                            ├── Dropout(p=0.30)
                            └── Linear(2048 → 1)
```

**Training configuration:**

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | SGD (momentum=0.9, weight\_decay=1e-4) |
| Learning rate | 5e-4 |
| Scheduler | ReduceLROnPlateau (factor=0.1, patience=4) |
| Loss | BCEWithLogitsLoss |
| Batch size | 16 |
| Epochs | 50 |
| Train / Val split | 416 / 116 images |

---

## Data Pipeline

**Train transforms:**
1. Center crop to 400×400
2. Convert to tensor
3. Slice off bottom 50px (removes measurement overlays)
4. Resize to 224×224
5. Random horizontal flip
6. Random rotation ±15°
7. Random resized crop (scale 0.8–1.0)
8. ImageNet normalization

**Validation transforms:**
1. Center crop to 400×400
2. Resize to 224×224
3. Convert to tensor
4. ImageNet normalization

---

## Evaluation

After training, the notebook produces:

- **ROC Curve** with AUC score
- **Optimal threshold** via Youden's J Statistic (`argmax(TPR - FPR)`)
- **Confusion matrix** using the optimal threshold
- **Loss curves** (train vs. validation per epoch)
- **Grad-CAM heatmap** overlaid on the original ultrasound
- **Bounding box** drawn around the highest-activation region
- **Prediction GIF** cycling through 5 validation samples

---

## Requirements

```
torch
torchvision
numpy
pandas
matplotlib
seaborn
scikit-learn
Pillow
opencv-python
pytorch-grad-cam
imageio
openpyxl
```

Install with:
```bash
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn pillow opencv-python pytorch-grad-cam imageio openpyxl
```

---

## Usage

1. Clone the repo and open `pedAppendicitis_3.ipynb` in Jupyter or VS Code.
2. Run the first two cells — the dataset will download and extract automatically (~1 GB).
3. Run all remaining cells to train the model and generate evaluation plots.
4. The best model checkpoint is saved as `best_modelCC1wcropv3.pth`.

---

## Credits

- Original repository: [pyrjjvm/appendicitsCNN](https://github.com/pyrjjvm/appendicitsCNN) by [@pyrjjvm](https://github.com/pyrjjvm)
- Dataset: Regensburg Pediatric Appendicitis Dataset, Children's Hospital St. Hedwig, Germany
