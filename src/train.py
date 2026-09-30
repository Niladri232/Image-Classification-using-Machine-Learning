import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .config import (
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    MODELS_DIR,
    PCA_VARIANCE,
    RESULTS_DIR,
    TOTAL_FEATURES,
)
from .data_loader import discover_images, load_image
from .evaluation import evaluate_model
from .feature_extraction import extract_dataset_features
from .models import build_models
from .preprocessing import PCAProcessor


def run_experiment(
    dataset_dir: str,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
):
    results_dir = Path(RESULTS_DIR)
    models_dir = Path(MODELS_DIR)

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("HOLLYWOOD CELEBRITY FACIAL RECOGNITION — CLASSICAL ML")
    print("=" * 72)

    image_paths, labels = discover_images(dataset_dir)

    print(f"Images discovered : {len(image_paths)}")
    print(f"Classes            : {len(set(labels))}")

    print("\nExtracting 4096-dimensional hybrid features...")
    X = extract_dataset_features(image_paths, load_image)
    y_text = np.asarray(labels)

    if X.shape[1] != TOTAL_FEATURES:
        raise RuntimeError(
            f"Feature matrix has {X.shape[1]} dimensions, expected {TOTAL_FEATURES}."
        )

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_text)

    np.save(results_dir / "features.npy", X)
    np.save(results_dir / "labels.npy", y)
    np.save(results_dir / "class_names.npy", encoder.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    print(f"\nTrain samples      : {len(X_train)}")
    print(f"Test samples       : {len(X_test)}")
    print(f"Original features  : {X.shape[1]}")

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

    joblib.dump(processor, models_dir / "scaler_pca.joblib")

    models = build_models(random_state=random_state)

    all_results = []

    for model_name, model in models.items():
        print("\n" + "-" * 72)
        print(f"Training {model_name}")
        print("-" * 72)

        start = time.perf_counter()
        model.fit(X_train_pca, y_train)
        train_seconds = time.perf_counter() - start

        result = evaluate_model(
            model_name,
            model,
            X_test_pca,
            y_test,
            results_dir,
        )

        result["train_time_seconds"] = train_seconds
        result["pca_components"] = processor.n_components_
        result["pca_variance_retained"] = processor.explained_variance_ratio_sum_
        result["feature_dimensions"] = TOTAL_FEATURES

        all_results.append(result)

        joblib.dump(model, models_dir / f"{model_name}.joblib")

        print(f"Accuracy           : {result['accuracy']:.4f}")
        print(f"Macro F1           : {result['macro_f1']:.4f}")
        print(f"Training time      : {train_seconds:.2f} sec")

    comparison = pd.DataFrame(all_results)
    comparison = comparison.sort_values("accuracy", ascending=False)

    comparison.to_csv(
        results_dir / "model_comparison.csv",
        index=False,
    )

    metadata = {
        "dataset_directory": str(Path(dataset_dir).resolve()),
        "number_of_images": int(len(image_paths)),
        "number_of_classes": int(len(encoder.classes_)),
        "classes": encoder.classes_.tolist(),
        "feature_dimensions": TOTAL_FEATURES,
        "feature_definition": "2048 raw pixels + 2048 Haar-wavelet features",
        "test_size": test_size,
        "random_state": random_state,
        "pca_variance_target": PCA_VARIANCE,
        "pca_components": processor.n_components_,
        "pca_variance_retained": processor.explained_variance_ratio_sum_,
    }

    with open(results_dir / "experiment_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\n" + "=" * 72)
    print("MODEL COMPARISON")
    print("=" * 72)
    print(comparison.to_string(index=False))

    print("\nExperiment completed.")
    print(f"Results saved to: {results_dir.resolve()}")
    print(f"Models saved to : {models_dir.resolve()}")
