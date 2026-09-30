# Hollywood Celebrity Facial Recognition — Classical ML

An end-to-end classical machine-learning pipeline for celebrity face classification using the Kaggle Hollywood Celebrity Facial Recognition Dataset.

## Project objective

The project investigates whether classical machine-learning models can classify celebrity faces using engineered image features rather than a deep CNN.

The pipeline uses:

1. Image preprocessing and grayscale conversion
2. A **4096-dimensional hybrid feature representation**
   - 2048 normalized raw-pixel features
   - 2048 Haar-wavelet features
3. Stratified train/test splitting
4. PCA fitted **only on the training data**
5. Three classical classifiers:
   - SVM with RBF kernel
   - Random Forest
   - Logistic Regression
6. Accuracy, macro/weighted precision, recall, F1-score
7. Confusion matrices and a model comparison table

## Dataset

Kaggle: Hollywood Celebrity Facial Recognition Dataset.

The local dataset is expected at:

```text
D:\ML Project\Celeb Dataset
```

Do **not** commit the dataset to GitHub. The repository contains code and results, while the dataset path remains local.

## Feature representation

Each image is resized to `64 × 64` grayscale.

The final feature vector has exactly 4096 dimensions:

```text
2048 raw-pixel features
+
2048 Haar-wavelet features
=
4096 features
```

The raw pixels are resized from the 64×64 image to 32×64, giving 2048 values.

For the wavelet branch, a one-level 2D Haar transform is computed. The four coefficient bands are resized to 32×64 each and concatenated, producing 8192 values; these are then reduced to 2048 deterministic wavelet features by resizing the concatenated representation to 32×64.

This keeps the experiment fixed at 4096 dimensions while combining spatial intensity information with multi-resolution frequency information.

## Leakage prevention

The train/test split happens before model fitting.

PCA is fitted only on the training features:

```text
X_train -> StandardScaler -> PCA
X_test  -> same fitted scaler -> same fitted PCA
```

No test labels or test-derived statistics are used during training.

## Repository structure

```text
celebrity-classification-ml/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── feature_extraction.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   └── train.py
│
├── scripts/
│   └── run_experiment.py
│
├── results/
│   └── .gitkeep
│
├── models/
│   └── .gitkeep
│
└── data/
    └── .gitkeep
```

## Installation — Windows CMD

```cmd
cd /d "D:\ML Project"
mkdir celebrity-classification-ml
cd celebrity-classification-ml
```

Copy the repository files into this directory, then create a virtual environment:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

From the repository root:

```cmd
python scripts\run_experiment.py --data "D:\ML Project\Celeb Dataset"
```

For a faster smoke test:

```cmd
python scripts\run_experiment.py --data "D:\ML Project\Celeb Dataset" --test-size 0.2 --random-state 42
```

Results will be saved under:

```text
results\
models\
```

## Expected output

The experiment reports:

- number of images
- number of classes
- feature dimensionality
- PCA dimensionality
- model training time
- test accuracy
- macro precision/recall/F1
- weighted precision/recall/F1
- confusion matrices

## Reproducibility

The default random seed is `42`.

The experiment records the feature dimensionality, split configuration and PCA variance target in the generated results.

## Why classical ML?

This project is deliberately focused on classical machine learning. The objective is to study how handcrafted image representations and dimensionality reduction interact with different classifiers.

A CNN/deep-learning baseline can be added later as a separate experiment rather than replacing this pipeline.
