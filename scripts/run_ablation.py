import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

# Allow execution as:
# python scripts\run_ablation.py
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    PCA_VARIANCE,
    RESULTS_DIR,
)
from src.data_loader import discover_images, load_image
from src.feature_extraction import raw_pixel_features, wavelet_features
from src.preprocessing import PCAProcessor


def extract_ablation_features(image_paths, feature_type):
    """
    Extract features for controlled feature ablation.

    feature_type:
        raw      -> 2048 raw-pixel features
        wavelet  -> 2048 wavelet features
        hybrid   -> 4096 raw + wavelet features
    """
    feature_rows = []

    total = len(image_paths)

    for index, path in enumerate(image_paths, start=1):
        image = load_image(path, (64, 64))

        raw = raw_pixel_features(image)
        wavelet = wavelet_features(image)

        if feature_type == "raw":
            features = raw

        elif feature_type == "wavelet":
            features = wavelet

        elif feature_type == "hybrid":
            features = np.concatenate([raw, wavelet])

        else:
            raise ValueError(
                f"Unknown feature type: {feature_type}"
            )

        feature_rows.append(features.astype(np.float32))

        if index % 100 == 0 or index == total:
            print(
                f"Feature extraction "
                f"[{feature_type:7s}]: {index}/{total}"
            )

    return np.vstack(feature_rows).astype(np.float32)


def evaluate_svm_ablation(
    feature_type,
    X,
    y,
    X_train,
    X_test,
    y_train,
    y_test,
    results_dir,
    random_state,
):
    """
    Train and evaluate the same baseline RBF-SVM
    on one feature representation.
    """

    print("\n" + "=" * 72)
    print(f"FEATURE REPRESENTATION: {feature_type.upper()}")
    print("=" * 72)

    print(f"Original feature dimensions: {X.shape[1]}")

    # ---------------------------------------------------------------
    # StandardScaler + PCA
    # ---------------------------------------------------------------
    print("\nFitting StandardScaler + PCA on training data only...")

    processor = PCAProcessor(
        variance_target=PCA_VARIANCE,
        random_state=random_state,
    )

    X_train_pca = processor.fit_transform(X_train)
    X_test_pca = processor.transform(X_test)

    print(f"PCA components     : {processor.n_components_}")
    print(
        f"Variance retained  : "
        f"{processor.explained_variance_ratio_sum_:.4f}"
    )

    # ---------------------------------------------------------------
    # EXACT BASELINE SVM CONFIGURATION
    # ---------------------------------------------------------------
    model = SVC(
        kernel="rbf",
        C=10.0,
        gamma="scale",
        probability=False,
        random_state=random_state,
    )

    print("\nTraining baseline SVM_RBF...")
    print("  kernel       = rbf")
    print("  C            = 10.0")
    print("  gamma        = scale")
    print("  probability  = False")

    start = time.perf_counter()

    model.fit(X_train_pca, y_train)

    train_seconds = time.perf_counter() - start

    # ---------------------------------------------------------------
    # Predictions
    # ---------------------------------------------------------------
    y_pred = model.predict(X_test_pca)

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
    )

    accuracy = accuracy_score(y_test, y_pred)

    macro_precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0,
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0,
    )

    weighted_precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    weighted_recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    result = {
        "feature_representation": feature_type,
        "feature_dimensions": X.shape[1],
        "pca_components": processor.n_components_,
        "pca_variance_retained": processor.explained_variance_ratio_sum_,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "train_time_seconds": train_seconds,
    }

    print("\nResults")
    print("-" * 40)
    print(f"Accuracy           : {accuracy:.4f}")
    print(f"Macro Precision    : {macro_precision:.4f}")
    print(f"Macro Recall       : {macro_recall:.4f}")
    print(f"Macro F1           : {macro_f1:.4f}")
    print(f"Weighted Precision : {weighted_precision:.4f}")
    print(f"Weighted Recall    : {weighted_recall:.4f}")
    print(f"Weighted F1        : {weighted_f1:.4f}")
    print(f"Training time      : {train_seconds:.2f} sec")

    return result


def run_ablation(
    dataset_dir,
    test_size=DEFAULT_TEST_SIZE,
    random_state=DEFAULT_RANDOM_STATE,
):
    """
    Run a controlled feature ablation experiment.

    The train/test split is created ONCE and reused across
    all feature representations.
    """

    # Dedicated output directory.
    # The original baseline results are NOT overwritten.
    results_dir = Path(RESULTS_DIR) / "feature_ablation"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("FEATURE ABLATION STUDY")
    print("HOLLYWOOD CELEBRITY FACIAL RECOGNITION")
    print("=" * 72)

    image_paths, labels = discover_images(dataset_dir)

    print(f"\nImages discovered : {len(image_paths)}")
    print(f"Classes            : {len(set(labels))}")

    # ---------------------------------------------------------------
    # Encode labels
    # ---------------------------------------------------------------
    encoder = LabelEncoder()
    y = encoder.fit_transform(np.asarray(labels))

    # ---------------------------------------------------------------
    # ONE fixed stratified split
    # ---------------------------------------------------------------
    indices = np.arange(len(image_paths))

    train_indices, test_indices = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    print(f"\nTrain samples      : {len(train_indices)}")
    print(f"Test samples       : {len(test_indices)}")
    print(f"Random state       : {random_state}")
    print(f"Test size          : {test_size}")

    # ---------------------------------------------------------------
    # Run the three representations
    # ---------------------------------------------------------------
    all_results = []

    for feature_type in ["raw", "wavelet", "hybrid"]:

        print("\n" + "#" * 72)
        print(f"# Running {feature_type.upper()} feature experiment")
        print("#" * 72)

        X = extract_ablation_features(
            image_paths,
            feature_type,
        )

        X_train = X[train_indices]
        X_test = X[test_indices]

        y_train = y[train_indices]
        y_test = y[test_indices]

        result = evaluate_svm_ablation(
            feature_type=feature_type,
            X=X,
            y=y,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            results_dir=results_dir,
            random_state=random_state,
        )

        all_results.append(result)

        # Save feature matrix separately for reproducibility.
        np.save(
            results_dir / f"{feature_type}_features.npy",
            X,
        )

    # ---------------------------------------------------------------
    # Comparison table
    # ---------------------------------------------------------------
    comparison = pd.DataFrame(all_results)

    comparison = comparison.sort_values(
        "macro_f1",
        ascending=False,
    )

    comparison.to_csv(
        results_dir / "ablation_comparison.csv",
        index=False,
    )

    # ---------------------------------------------------------------
    # Save experiment metadata
    # ---------------------------------------------------------------
    metadata = {
        "experiment": "Controlled Feature Ablation",
        "dataset_directory": str(Path(dataset_dir).resolve()),
        "number_of_images": int(len(image_paths)),
        "number_of_classes": int(len(encoder.classes_)),
        "classes": encoder.classes_.tolist(),
        "feature_representations": {
            "raw": "2048 raw grayscale pixel features",
            "wavelet": "2048 Haar wavelet features",
            "hybrid": "2048 raw + 2048 Haar wavelet features",
        },
        "image_size": "64x64",
        "test_size": test_size,
        "random_state": random_state,
        "pca_variance_target": PCA_VARIANCE,
        "preprocessing": "StandardScaler + PCA fitted on training data only",
        "classifier": {
            "type": "SVM",
            "kernel": "rbf",
            "C": 10.0,
            "gamma": "scale",
            "probability": False,
        },
        "test_set_reused_across_representations": True,
    }

    import json

    with open(
        results_dir / "ablation_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=2)

    # ---------------------------------------------------------------
    # Final output
    # ---------------------------------------------------------------
    print("\n" + "=" * 72)
    print("FEATURE ABLATION COMPARISON")
    print("=" * 72)

    display_columns = [
        "feature_representation",
        "feature_dimensions",
        "pca_components",
        "pca_variance_retained",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "train_time_seconds",
    ]

    print(
        comparison[display_columns].to_string(
            index=False
        )
    )

    print("\n" + "=" * 72)
    print("ABLATION COMPLETED")
    print("=" * 72)

    print(
        f"\nResults saved to:\n"
        f"{results_dir.resolve()}"
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run controlled feature ablation for "
            "the celebrity classification project."
        )
    )

    parser.add_argument(
        "--data",
        required=True,
        help="Path to the celebrity dataset.",
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Fraction of data reserved for testing.",
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed.",
    )

    args = parser.parse_args()

    if not 0.0 < args.test_size < 1.0:
        raise ValueError(
            "--test-size must be between 0 and 1."
        )

    run_ablation(
        dataset_dir=args.data,
        test_size=args.test_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()