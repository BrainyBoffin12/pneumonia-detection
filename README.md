# Pneumonia Detection from Chest X-Ray Images Using Deep Learning

## 1. Project Overview

This project explores the use of deep learning for the binary classification of chest X-ray images into two categories:

- **NORMAL**: No evidence of pneumonia.
- **PNEUMONIA**: Evidence of pneumonia.

The main objective is to investigate whether transfer learning with MobileNetV2 can improve the performance of a lightweight convolutional neural network (CNN) for pneumonia classification.

The project also examines the model's ability to generalize to unseen images, with particular attention to false-positive predictions and differences in image characteristics.

**Selected model:** Fine-tuned MobileNetV2 with aspect-ratio-preserving preprocessing (`resize_with_pad`).

## 2. Dataset

The project uses the **Chest X-Ray Images (Pneumonia)** dataset by Paul Mooney, obtained from Kaggle.

- **Dataset:** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Original source:** Guangzhou Women and Children's Medical Center
- **Total images:** 5,856
- **Image type:** Pediatric chest X-ray images

### Original Dataset Distribution

| Split      |    NORMAL | PNEUMONIA |     Total |
| ---------- | --------: | --------: | --------: |
| Training   |     1,341 |     3,875 |     5,216 |
| Validation |         8 |         8 |        16 |
| Testing    |       234 |       390 |       624 |
| **Total**  | **1,583** | **4,273** | **5,856** |

### Data Preparation

The original training and validation images were combined to create a development dataset. This dataset was then divided into training and validation subsets using an 85/15 stratified split, with `random_state=42`.

A filename-based grouped splitting strategy was used to reduce the possibility of related images appearing in both subsets. These filename-derived groups are candidate identifiers and do not establish verified patient identities.

The original test set was kept separate from training and model selection.

The resulting manifests are:

| File                     | Images |
| ------------------------ | -----: |
| `train_grouped.csv`      |  4,442 |
| `validation_grouped.csv` |    790 |
| `test_original.csv`      |    624 |

The official test set was subsequently used for post-hoc diagnostic analysis. Its results were not used for threshold tuning or model selection.

### Dataset Setup

Download the dataset from Kaggle and extract it so that the directory structure is:

```text
data/
└── raw/
    └── chest_xray/
        ├── train/
        │   ├── NORMAL/
        │   └── PNEUMONIA/
        ├── val/
        │   ├── NORMAL/
        │   └── PNEUMONIA/
        └── test/
            ├── NORMAL/
            └── PNEUMONIA/
```

The processed CSV manifests are provided in `data/processed/`. Their image paths are relative to the project directory.

**Note:** The raw dataset is not included in this repository. Users must download it separately from Kaggle and respect its original terms of use.

## 3. Methodology

The project explored two main approaches:

1. A custom CNN trained from scratch, used as a baseline.
2. MobileNetV2 using transfer learning and fine-tuning, selected as the main approach.

The CNN experiments are retained in the `experiments/` directory for reference.

### 3.1 Image Preprocessing

All images are processed using TensorFlow.

The main preprocessing pipeline includes:

- Reading and decoding images.
- Converting images to three color channels.
- Resizing images to `224 × 224`.
- Preserving the original aspect ratio using `resize_with_pad`.
- Scaling pixel values to the range `[0, 1]`.
- Creating batches of 16 images.

MobileNetV2 preprocessing is then applied within the model.

### 3.2 MobileNetV2 Architecture

MobileNetV2 was selected because it is a lightweight convolutional neural network designed for efficient image recognition.

The architecture consists of:

- MobileNetV2 pretrained on ImageNet, without its original classification head.
- Global Average Pooling.
- Dropout with a rate of 0.3.
- A Dense output layer with one neuron and sigmoid activation.

The sigmoid output represents the predicted probability of the PNEUMONIA class.

### 3.3 Training Strategy

Training was performed in two stages.

**Stage 1: Frozen Feature Extraction**

- ImageNet pretrained weights were loaded.
- The MobileNetV2 base was frozen.
- Only the newly added classification layers were trained.
- Adam optimizer with a learning rate of `0.0001`.
- Maximum of 20 epochs.

**Stage 2: Fine-Tuning**

- The MobileNetV2 base was partially unfrozen.
- The last 30 layers were made trainable, except Batch Normalization layers, which remained frozen.
- Adam optimizer with a learning rate of `0.00001`.
- Maximum of 15 epochs.

Early stopping was used in both stages to limit overfitting. The best model checkpoints were selected based on validation loss.

The random seed was set to 42.

## 4. Results

The fine-tuned MobileNetV2 model was evaluated on both the validation set and the original test set, using a fixed classification threshold of 0.5.

### 4.1 Main Model Performance

| Metric      | Validation | Official Test |
| ----------- | ---------: | ------------: |
| Accuracy    |     98.61% |        80.45% |
| Precision   |     99.15% |        76.48% |
| Recall      |     98.98% |        99.23% |
| Specificity |     97.54% |        49.15% |
| F1-score    |     99.06% |        86.38% |
| ROC-AUC     |     99.90% |        96.91% |

### 4.2 Confusion Matrix — Official Test Set

|                  | Predicted NORMAL | Predicted PNEUMONIA |
| ---------------- | ---------------: | ------------------: |
| Actual NORMAL    |              115 |                 119 |
| Actual PNEUMONIA |                3 |                 387 |

The model correctly identified most pneumonia images, achieving a recall of 99.23%.

However, it incorrectly classified 119 NORMAL images as PNEUMONIA. This resulted in a specificity of only 49.15%.

### 4.3 Comparison with the Custom CNN Baseline

| Metric      | Custom CNN | Fine-Tuned MobileNetV2 |
| ----------- | ---------: | ---------------------: |
| Accuracy    |     74.84% |                 80.45% |
| Precision   |     71.45% |                 76.48% |
| Recall      |     99.49% |                 99.23% |
| Specificity |     33.76% |                 49.15% |
| F1-score    |     83.17% |                 86.38% |
| ROC-AUC     |     90.68% |                 96.91% |

MobileNetV2 improved overall performance, particularly in accuracy, specificity, and ROC-AUC. Nevertheless, the results reveal that high validation performance does not necessarily translate into equivalent performance on the official test set.

### 4.4 Image Geometry Investigation

A post-hoc analysis examined whether image characteristics could be associated with false-positive predictions.

The analysis found a high false-positive rate among NORMAL test images with an aspect ratio greater than 1.5.

This suggests that image geometry or acquisition-related differences may contribute to the observed generalization problem.

However, this association does not establish causation. Further controlled experiments would be necessary to confirm the hypothesis.

## 5. Discussion and Limitations

The experiments demonstrate that transfer learning with MobileNetV2 can improve pneumonia classification performance compared with the custom CNN baseline.

However, several limitations must be considered:

- A significant performance gap exists between validation and official test results.
- The model produces a substantial number of false-positive predictions.
- The dataset contains pediatric chest X-ray images, so performance on adult populations cannot be assumed.
- Filename-based grouping does not guarantee verified patient-level separation.
- Image acquisition and geometry differences may affect model predictions.
- The official test set was used for post-hoc diagnostic analysis, so its results should be interpreted accordingly.

The model is an experimental academic prototype, not a clinically validated diagnostic system.

## 6. Repository Structure

```text
Pneumonia-Detection/
│
├── data/
│   ├── raw/
│   │   └── chest_xray/              # Downloaded dataset (not tracked)
│   └── processed/
│       ├── train_grouped.csv
│       ├── validation_grouped.csv
│       ├── test_original.csv
│       └── ...
│
├── experiments/
│   └── cnn_baseline/                # Archived CNN experiments
│
├── models/
│   └── best_mobilenetv
```
