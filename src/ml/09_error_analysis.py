"""09_error_analysis.py Analyzes the errors of the baseline model on the val split."""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

# ============================================================
# 2. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "data" / "prepared"

CHECK_100 = False         
TAG = "check100" if CHECK_100 else "full"

PREDICTIONS = ROOT / "reports" / "08_baseline" / TAG / "val_predictions.csv"
REPORTS = ROOT / "reports" / "09_error_analysis" / TAG

WEAK_F1 = 0.90             
WEAK_CLASSES = 6           
EXAMPLES_PER_CLASS = 4
TOP_PAIRS = 15
HIGH_CONFIDENCE = 0.90
THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)

REPORTS.mkdir(parents=True, exist_ok=True)

errors = []
warnings = []

# ============================================================
# 3. COMMON FUNCTIONS
# ============================================================

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(REPORTS / filename, dpi=150)
    plt.close()

def load_rgb(path):
    """Loads an image from a project-relative path as an RGB array."""

    with Image.open(ROOT / path) as img:
        return np.asarray(img.convert("RGB"))

def load_predictions():
    """Loads val predictions of the baseline and the class list."""

    if not PREDICTIONS.exists():
        raise SystemExit(f"No {PREDICTIONS}. Run 07_baseline.py first.")

    df = pd.read_csv(PREDICTIONS)
    needed = {"path", "true", "pred", "confidence", "correct"}
    if not needed.issubset(df.columns):
        raise SystemExit(f"Missing columns in predictions: {sorted(needed - set(df.columns))}")

    with open(PREPARED / "classes.json", encoding="utf-8") as f:
        info = json.load(f)

    classes = sorted(info["class_to_idx"], key=info["class_to_idx"].get)
    crop_of_class = info["crop_of_class"]

    df["correct"] = df["correct"].astype(bool)
    df["true_crop"] = df["true"].map(crop_of_class)
    df["pred_crop"] = df["pred"].map(crop_of_class)
    return df, classes

# ============================================================
# 4. METRICS BY CLASS AND CROP
# ============================================================

def analyze_classes(df, classes):
    """Precision, recall and F1 of every class. Returns the table sorted by F1."""

    precision, recall, f1, support = precision_recall_fscore_support(
        df["true"], df["pred"], labels=classes, zero_division=0
    )
    table = pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "support": support},
        index=classes,
    ).round(4)
    table = table.sort_values("f1")
    table.to_csv(REPORTS / "class_metrics.csv", index_label="class")

    print("\nMetrics by class (weakest first):")
    print(table.to_string())
    print(f"\nAccuracy: {df['correct'].mean():.4f}, macro-F1: {table['f1'].mean():.4f}")

    for label, row in table.iterrows():
        if row["support"] == 0:
            warnings.append(f"{label}: no val images")
        elif row["f1"] < WEAK_F1:
            warnings.append(f"{label}: F1 {row['f1']:.3f} (recall {row['recall']:.3f}, precision {row['precision']:.3f})")
    return table

def analyze_crops(df):
    """Accuracy by crop and the share of errors where the model confuses one crop with another."""

    table = df.groupby("true_crop").agg(
        images=("path", "count"),
        accuracy=("correct", "mean"),
    ).round(4)
    table.to_csv(REPORTS / "crop_metrics.csv")

    wrong = df[~df["correct"]]
    cross = wrong[wrong["true_crop"] != wrong["pred_crop"]]

    print("\nAccuracy by crop:")
    print(table.to_string())
    print(f"\nErrors: {len(wrong)} of {len(df)} ({len(wrong) / len(df) * 100:.1f}%)")

    if len(wrong) > 0:
        print(f"Errors between DIFFERENT crops: {len(cross)} ({len(cross) / len(wrong) * 100:.1f}% of errors)")

# ============================================================
# 5. CONFUSION MATRIX
# ============================================================

def analyze_confusion(df, classes):
    """Saves the confusion matrix, its plot and the most frequent confused pairs."""

    matrix = confusion_matrix(df["true"], df["pred"], labels=classes)
    pd.DataFrame(matrix, index=classes, columns=classes).to_csv(REPORTS / "confusion_matrix.csv")

    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros(matrix.shape, dtype=float), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(13, 11))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=6)
    ax.set_yticklabels(classes, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (share of the true class)")
    fig.colorbar(image, ax=ax, fraction=0.04)
    save_plot("confusion_matrix.png")

    rows = []
    for i, true_label in enumerate(classes):
        for j, pred_label in enumerate(classes):
            if i != j and matrix[i, j] > 0:
                rows.append({
                    "true": true_label,
                    "pred": pred_label,
                    "count": int(matrix[i, j]),
                    "share_of_true_%": round(float(normalized[i, j] * 100), 1),
                })

    pairs = pd.DataFrame(rows)
    if pairs.empty:
        print("\nNo confused pairs: all val images are correct.")
        return

    pairs = pairs.sort_values("count", ascending=False)
    pairs.to_csv(REPORTS / "confused_pairs.csv", index=False)

    print(f"\nTop {TOP_PAIRS} confused pairs:")
    print(pairs.head(TOP_PAIRS).to_string(index=False))

# ============================================================
# 6. CONFIDENCE
# ============================================================

def analyze_confidence(df):
    """Compares the confidence of correct and wrong predictions.

    The coverage table shows what happens if the model answers 'not sure'
    below a threshold (used later to choose the threshold in 11_final_eval)."""

    right = df[df["correct"]]
    wrong = df[~df["correct"]]

    print("\nConfidence:")
    print(f"Mean confidence, correct: {right['confidence'].mean():.3f}")
    if len(wrong) > 0:
        print(f"Mean confidence, wrong:   {wrong['confidence'].mean():.3f}")
        confident = int((wrong["confidence"] >= HIGH_CONFIDENCE).sum())
        print(f"Wrong with confidence >= {HIGH_CONFIDENCE}: {confident} ({confident / len(wrong) * 100:.1f}% of errors)")

    rows = []
    for threshold in THRESHOLDS:
        kept = df[df["confidence"] >= threshold]
        rows.append({
            "threshold": threshold,
            "coverage_%": round(len(kept) / len(df) * 100, 1),
            "accuracy_on_kept_%": round(float(kept["correct"].mean() * 100), 2) if len(kept) > 0 else np.nan,
        })

    table = pd.DataFrame(rows)
    table.to_csv(REPORTS / "confidence_thresholds.csv", index=False)
    print("\nCoverage and accuracy by confidence threshold:")
    print(table.to_string(index=False))

    plt.figure(figsize=(7, 4))
    plt.hist(right["confidence"], bins=20, range=(0, 1), alpha=0.7, label="correct")
    if len(wrong) > 0:
        plt.hist(wrong["confidence"], bins=20, range=(0, 1), alpha=0.7, label="wrong")
    plt.yscale("log")
    plt.xlabel("Confidence")
    plt.ylabel("Images (log scale)")
    plt.title("Confidence of correct and wrong predictions")
    plt.legend()
    save_plot("confidence_hist.png")

# ============================================================
# 7. EXAMPLES OF ERRORS
# ============================================================

def show_errors(df, class_table):
    """Most confident errors of the weakest classes: look at them by eye."""

    wrong = df[~df["correct"]]
    if wrong.empty:
        print("\nNo errors to show.")
        return

    weak = [c for c in class_table.index if (wrong["true"] == c).any()][:WEAK_CLASSES]
    fig, axes = plt.subplots(
        len(weak), EXAMPLES_PER_CLASS,
        figsize=(2.6 * EXAMPLES_PER_CLASS, 2.8 * len(weak)), squeeze=False,
    )

    for row, label in enumerate(weak):
        part = wrong[wrong["true"] == label].nlargest(EXAMPLES_PER_CLASS, "confidence")

        for col in range(EXAMPLES_PER_CLASS):
            ax = axes[row, col]
            ax.axis("off")
            if col >= len(part):
                continue

            item = part.iloc[col]
            ax.imshow(load_rgb(item["path"]))
            ax.set_title(f"{item['pred']}\nconf {item['confidence']:.2f}", fontsize=6)
            if col == 0:
                ax.text(0, 1.28, f"TRUE: {label}", transform=ax.transAxes, fontsize=8, weight="bold")

    save_plot("error_examples.png")
    wrong.sort_values("confidence", ascending=False).to_csv(REPORTS / "errors_list.csv", index=False)

# ============================================================
# 8. MAIN
# ============================================================

def main():

    print("Loading predictions...")
    df, classes = load_predictions()
    print(f"Val images: {len(df)}, classes: {len(classes)}, run: {TAG}")

    print("\n1. Metrics by class")
    class_table = analyze_classes(df, classes)

    print("\n2. Metrics by crop")
    analyze_crops(df)

    print("\n3. Confusion matrix")
    analyze_confusion(df, classes)

    print("\n4. Confidence")
    analyze_confidence(df)

    print("\n5. Examples of errors")
    show_errors(df, class_table)

    print("=" * 50)

    for warning in warnings:
        print("WARNING:", warning)
    if errors:
        raise SystemExit("CRITICAL PROBLEMS:\n" + "\n".join(errors))

    print(
        f"Error analysis completed. Warnings: {len(warnings)}. "
        f"Reports in {REPORTS}"
    )

if __name__ == "__main__":
    main()