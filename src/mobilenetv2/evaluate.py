
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from src.mobilenetv2.data_pipeline import (
    load_manifests,
    create_dataset,
    preprocess_image_pad
)


PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

THRESHOLD = 0.50


def evaluate_model(model_path, dataset_root):
    """Evaluate a saved MobileNetV2 model on the official test set."""

    _, _, test_df = load_manifests(
        dataset_root,
        PROJECT_DIR / "data" / "processed"
    )

    test_dataset = create_dataset(
        test_df,
        preprocess_image_pad
    )

    model = tf.keras.models.load_model(model_path)

    y_true = (
        test_df["label"] == "PNEUMONIA"
    ).astype(int).values

    y_prob = model.predict(test_dataset).ravel()
    y_pred = (y_prob >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred
    ).ravel()

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "specificity": tn / (tn + fp),
        "f1_score": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob)
    }

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_true, y_pred))

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_true,
        y_pred,
        target_names=["NORMAL", "PNEUMONIA"]
    ))

    print("\nTEST METRICS")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([metrics]).to_csv(
        RESULTS_DIR / "mobilenetv2_finetuned_test_metrics.csv",
        index=False
    )

    pd.DataFrame(
        confusion_matrix(y_true, y_pred),
        index=["NORMAL", "PNEUMONIA"],
        columns=["Predicted_NORMAL", "Predicted_PNEUMONIA"]
    ).to_csv(
        RESULTS_DIR / "mobilenetv2_finetuned_test_confusion_matrix.csv"
    )

    pd.DataFrame({
        "y_true": y_true,
        "y_probability": y_prob,
        "y_prediction": y_pred
    }).to_csv(
        RESULTS_DIR / "mobilenetv2_finetuned_test_predictions.csv",
        index=False
    )

    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-root",
        required=True
    )

    args = parser.parse_args()

    evaluate_model(
        MODEL_DIR / "best_mobilenetv2_finetuned.keras",
        args.dataset_root
    )
