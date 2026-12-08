"""
Model Evaluation Script
=======================

Evaluates image_classifier.keras for Real vs Fake classification.

Expected model:
    C:/Users/prate/Desktop/major/models/image_classifier.keras

Expected test dataset:
    C:/Users/prate/Desktop/major/models/dataset/test/real
    C:/Users/prate/Desktop/major/models/dataset/test/fake

If your dataset is somewhere else, change TEST_DIR below.
"""

from pathlib import Path
import json
import sys

import numpy as np
import tensorflow as tf
import keras

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

# Folder containing this eval.py file
BASE_DIR = Path(__file__).resolve().parent

# Model is in the SAME folder as eval.py
MODEL_PATH = BASE_DIR / "image_classifier.keras"

# Change this if your test dataset is somewhere else
TEST_DIR = BASE_DIR / "dataset" / "test"

# Evaluation output folder
OUTPUT_DIR = BASE_DIR / "evaluation_results"

# Model input size
IMG_SIZE = (224, 224)

# Batch size for evaluation
BATCH_SIZE = 32

# Binary classification
CLASS_NAMES = ["real", "fake"]

# Probability >= threshold means FAKE
THRESHOLD = 0.5

# Image extensions
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_header(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def find_test_directory():
    """
    Try several likely locations for the test dataset.
    """

    possible_dirs = [
        BASE_DIR / "dataset" / "test",
        BASE_DIR.parent / "dataset" / "test",
        BASE_DIR / "test",
        BASE_DIR.parent / "test",
    ]

    for directory in possible_dirs:
        if directory.exists():
            real_dir = directory / "real"
            fake_dir = directory / "fake"

            if real_dir.exists() and fake_dir.exists():
                return directory

    return None


def count_images(directory):
    """Count supported image files recursively."""

    if not directory.exists():
        return 0

    count = 0

    for file in directory.rglob("*"):
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS:
            count += 1

    return count


def preprocess_image(image, label):
    """
    Apply ConvNeXt preprocessing.

    Training code uses:
        keras.applications.convnext.preprocess_input
    """

    image = tf.cast(image, tf.float32)

    image = keras.applications.convnext.preprocess_input(image)

    return image, label


def load_test_dataset(test_dir):
    """
    Load test dataset using the same class ordering:
        real = 0
        fake = 1
    """

    print_header("LOADING TEST DATASET")

    real_dir = test_dir / "real"
    fake_dir = test_dir / "fake"

    real_count = count_images(real_dir)
    fake_count = count_images(fake_dir)

    print(f"Test directory : {test_dir}")
    print(f"Real images    : {real_count}")
    print(f"Fake images    : {fake_count}")
    print(f"Total images   : {real_count + fake_count}")

    if real_count == 0:
        raise FileNotFoundError(
            f"\nNo real images found in:\n{real_dir}\n"
        )

    if fake_count == 0:
        raise FileNotFoundError(
            f"\nNo fake images found in:\n{fake_dir}\n"
        )

    dataset = keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        interpolation="bicubic",
    )

    dataset = dataset.map(
        preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset, real_count, fake_count


def get_predictions(model, dataset):
    """
    Get model predictions and true labels.
    """

    print_header("GENERATING PREDICTIONS")

    y_true = []
    y_prob = []

    batch_number = 0

    for images, labels in dataset:

        batch_number += 1

        predictions = model.predict(
            images,
            verbose=0,
        )

        predictions = np.asarray(predictions).reshape(-1)

        labels = np.asarray(labels).reshape(-1)

        y_prob.extend(predictions.tolist())
        y_true.extend(labels.tolist())

        if batch_number % 10 == 0:
            print(f"Processed {len(y_true)} images...")

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    # Clip probabilities in case of numerical issues
    y_prob = np.clip(y_prob, 0.0, 1.0)

    # Convert probabilities to classes
    y_pred = (y_prob >= THRESHOLD).astype(int)

    print(f"Total predictions: {len(y_pred)}")

    return y_true, y_pred, y_prob


def calculate_metrics(y_true, y_pred, y_prob):
    """
    Calculate classification metrics.
    """

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    # Confusion matrix:
    #
    #              Predicted
    #              Real  Fake
    # Actual Real   TN    FP
    # Actual Fake   FN    TP
    #
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    # ROC-AUC requires both classes to be present
    if len(np.unique(y_true)) == 2:
        roc_auc = roc_auc_score(
            y_true,
            y_prob,
        )

        average_precision = average_precision_score(
            y_true,
            y_prob,
        )
    else:
        roc_auc = None
        average_precision = None

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall_sensitivity": float(recall),
        "specificity": float(specificity),
        "f1_score": float(f1),
        "roc_auc": (
            float(roc_auc)
            if roc_auc is not None
            else None
        ),
        "average_precision_pr_auc": (
            float(average_precision)
            if average_precision is not None
            else None
        ),
        "threshold": THRESHOLD,
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "dataset": {
            "total": int(len(y_true)),
            "real": int(np.sum(y_true == 0)),
            "fake": int(np.sum(y_true == 1)),
        },
    }

    return metrics, cm


def print_metrics(metrics):
    """
    Print metrics nicely.
    """

    print_header("MODEL PERFORMANCE")

    print(f"Accuracy            : {metrics['accuracy']:.4f}")
    print(f"Precision           : {metrics['precision']:.4f}")
    print(f"Recall / Sensitivity: {metrics['recall_sensitivity']:.4f}")
    print(f"Specificity         : {metrics['specificity']:.4f}")
    print(f"F1 Score            : {metrics['f1_score']:.4f}")

    if metrics["roc_auc"] is not None:
        print(f"ROC-AUC             : {metrics['roc_auc']:.4f}")
    else:
        print("ROC-AUC             : N/A")

    if metrics["average_precision_pr_auc"] is not None:
        print(
            f"PR-AUC / Avg Prec   : "
            f"{metrics['average_precision_pr_auc']:.4f}"
        )
    else:
        print("PR-AUC / Avg Prec   : N/A")

    print()
    print("Confusion Matrix")
    print("----------------")

    cm = metrics["confusion_matrix"]

    print(f"True Negative  (TN): {cm['true_negative']}")
    print(f"False Positive (FP): {cm['false_positive']}")
    print(f"False Negative (FN): {cm['false_negative']}")
    print(f"True Positive  (TP): {cm['true_positive']}")


def print_classification_report(y_true, y_pred):
    """
    Print detailed classification report.
    """

    print_header("CLASSIFICATION REPORT")

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    print(report)

    return report


def print_probability_statistics(y_prob):
    """
    Print prediction probability statistics.
    """

    print_header("PROBABILITY STATISTICS")

    print(f"Minimum probability : {np.min(y_prob):.6f}")
    print(f"Maximum probability : {np.max(y_prob):.6f}")
    print(f"Mean probability    : {np.mean(y_prob):.6f}")
    print(f"Median probability  : {np.median(y_prob):.6f}")
    print(f"Std deviation       : {np.std(y_prob):.6f}")

    print()
    print("Probability distribution:")
    print()

    ranges = [
        (0.0, 0.1),
        (0.1, 0.2),
        (0.2, 0.3),
        (0.3, 0.4),
        (0.4, 0.5),
        (0.5, 0.6),
        (0.6, 0.7),
        (0.7, 0.8),
        (0.8, 0.9),
        (0.9, 1.0),
    ]

    for low, high in ranges:

        if high == 1.0:
            count = np.sum(
                (y_prob >= low) &
                (y_prob <= high)
            )
        else:
            count = np.sum(
                (y_prob >= low) &
                (y_prob < high)
            )

        print(
            f"{low:.1f} - {high:.1f}: "
            f"{count:6d}"
        )


# ============================================================
# PLOTS
# ============================================================

def save_confusion_matrix(cm, output_dir):
    """
    Save confusion matrix plot.
    """

    plt.figure(figsize=(7, 6))

    plt.imshow(
        cm,
        interpolation="nearest",
    )

    plt.title("Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(2)

    plt.xticks(
        tick_marks,
        CLASS_NAMES,
    )

    plt.yticks(
        tick_marks,
        CLASS_NAMES,
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    # Write numbers inside cells
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                horizontalalignment="center",
                verticalalignment="center",
                fontsize=18,
            )

    plt.tight_layout()

    path = output_dir / "confusion_matrix.png"

    plt.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {path}")


def save_roc_curve(y_true, y_prob, output_dir):
    """
    Save ROC curve.
    """

    if len(np.unique(y_true)) < 2:
        print("Skipping ROC curve: only one class exists.")
        return

    fpr, tpr, _ = roc_curve(
        y_true,
        y_prob,
    )

    auc = roc_auc_score(
        y_true,
        y_prob,
    )

    plt.figure(figsize=(7, 6))

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"ROC-AUC = {auc:.4f}",
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1,
        label="Random classifier",
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve")

    plt.legend(
        loc="lower right",
    )

    plt.grid(
        True,
        alpha=0.3,
    )

    plt.tight_layout()

    path = output_dir / "roc_curve.png"

    plt.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {path}")


def save_precision_recall_curve(
    y_true,
    y_prob,
    output_dir,
):
    """
    Save Precision-Recall curve.
    """

    if len(np.unique(y_true)) < 2:
        print(
            "Skipping Precision-Recall curve: "
            "only one class exists."
        )
        return

    precision, recall, _ = precision_recall_curve(
        y_true,
        y_prob,
    )

    ap = average_precision_score(
        y_true,
        y_prob,
    )

    plt.figure(figsize=(7, 6))

    plt.plot(
        recall,
        precision,
        linewidth=2,
        label=f"Average Precision = {ap:.4f}",
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")

    plt.title("Precision-Recall Curve")

    plt.legend(
        loc="lower left",
    )

    plt.grid(
        True,
        alpha=0.3,
    )

    plt.tight_layout()

    path = (
        output_dir /
        "precision_recall_curve.png"
    )

    plt.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {path}")


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    metrics,
    classification_report_text,
    output_dir,
):
    """
    Save evaluation results to JSON and TXT.
    """

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # JSON
    json_data = {
        "model_path": str(MODEL_PATH),
        "test_directory": str(TEST_DIR),
        "image_size": list(IMG_SIZE),
        "class_names": CLASS_NAMES,
        "positive_class": "fake",
        "metrics": metrics,
    }

    json_path = output_dir / "model_evaluation.json"

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            json_data,
            f,
            indent=4,
        )

    # Text report
    txt_path = output_dir / "evaluation_report.txt"

    with open(
        txt_path,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "AI GENERATED / REAL IMAGE CLASSIFIER\n"
        )
        f.write(
            "MODEL EVALUATION REPORT\n"
        )
        f.write(
            "=" * 60 + "\n\n"
        )

        f.write(
            f"Model: {MODEL_PATH}\n"
        )

        f.write(
            f"Test dataset: {TEST_DIR}\n\n"
        )

        f.write(
            "METRICS\n"
        )
        f.write(
            "-" * 60 + "\n"
        )

        for key, value in metrics.items():

            if isinstance(value, dict):
                f.write(f"\n{key}:\n")

                for k, v in value.items():
                    f.write(f"  {k}: {v}\n")

            else:
                f.write(
                    f"{key}: {value}\n"
                )

        f.write(
            "\n\nCLASSIFICATION REPORT\n"
        )
        f.write(
            "-" * 60 + "\n"
        )

        f.write(
            classification_report_text
        )

    print()
    print(f"Saved: {json_path}")
    print(f"Saved: {txt_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    print_header(
        "AI IMAGE CLASSIFIER - MODEL EVALUATION"
    )

    print(f"Script directory:")
    print(BASE_DIR)

    print()
    print(f"Model path:")
    print(MODEL_PATH)

    # --------------------------------------------------------
    # Check model
    # --------------------------------------------------------

    print_header("CHECKING MODEL")

    if not MODEL_PATH.exists():

        print()
        print("ERROR: Model not found.")
        print()
        print("Expected:")
        print(MODEL_PATH)
        print()

        print("Files in this folder:")

        for file in BASE_DIR.iterdir():
            print(f"  {file.name}")

        sys.exit(1)

    print("Model found.")
    print(
        f"Model size: "
        f"{MODEL_PATH.stat().st_size / (1024 * 1024):.2f} MB"
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print_header("LOADING MODEL")

    try:

        model = keras.models.load_model(
            str(MODEL_PATH)
        )

        print("Model loaded successfully.")

    except Exception as e:

        print()
        print("ERROR: Could not load model.")
        print()
        print(str(e))
        print()

        print(
            "Make sure TensorFlow/Keras installed on "
            "your computer is compatible with the model."
        )

        sys.exit(1)

    # --------------------------------------------------------
    # Print model information
    # --------------------------------------------------------

    print_header("MODEL INFORMATION")

    print(
        f"Input shape: "
        f"{model.input_shape}"
    )

    print(
        f"Output shape: "
        f"{model.output_shape}"
    )

    print(
        f"Number of layers: "
        f"{len(model.layers)}"
    )

    # --------------------------------------------------------
    # Find test dataset
    # --------------------------------------------------------

    test_dir = find_test_directory()

    if test_dir is None:

        print_header("TEST DATASET NOT FOUND")

        print(
            "Could not find a test dataset containing:"
        )

        print()
        print(
            "  test/"
        )
        print(
            "    real/"
        )
        print(
            "    fake/"
        )

        print()
        print(
            "Expected location:"
        )

        print(
            BASE_DIR / "dataset" / "test"
        )

        print()
        print(
            "Search your project for the test folder "
            "and update TEST_DIR near the top of eval.py."
        )

        sys.exit(1)

    # Update global test directory
    global TEST_DIR
    TEST_DIR = test_dir

    # --------------------------------------------------------
    # Load test dataset
    # --------------------------------------------------------

    dataset, real_count, fake_count = load_test_dataset(
        TEST_DIR
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    y_true, y_pred, y_prob = get_predictions(
        model,
        dataset,
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics, cm = calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    print_metrics(metrics)

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report_text = print_classification_report(
        y_true,
        y_pred,
    )

    # --------------------------------------------------------
    # Probability statistics
    # --------------------------------------------------------

    print_probability_statistics(
        y_prob
    )

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Save plots
    # --------------------------------------------------------

    print_header("SAVING GRAPHS")

    save_confusion_matrix(
        cm,
        OUTPUT_DIR,
    )

    save_roc_curve(
        y_true,
        y_prob,
        OUTPUT_DIR,
    )

    save_precision_recall_curve(
        y_true,
        y_prob,
        OUTPUT_DIR,
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    print_header("SAVING RESULTS")

    save_results(
        metrics,
        report_text,
        OUTPUT_DIR,
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print_header("EVALUATION COMPLETE")

    print(
        f"Accuracy : "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Precision: "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"Recall   : "
        f"{metrics['recall_sensitivity']:.4f}"
    )

    print(
        f"F1 Score : "
        f"{metrics['f1_score']:.4f}"
    )

    if metrics["roc_auc"] is not None:

        print(
            f"ROC-AUC  : "
            f"{metrics['roc_auc']:.4f}"
        )

    print()
    print(
        f"All evaluation files are in:"
    )
    print(
        OUTPUT_DIR
    )

    print()
    print("Done.")


if __name__ == "__main__":
    main()