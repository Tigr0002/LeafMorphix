"""12_final_eval.py Final evaluation: "not sure" threshold on real val, one run on test, final tables and plots."""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
import json
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

# ============================================================
# 2. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "data" / "prepared"
MANIFEST = PREPARED / "final_manifest.csv"
CLASSES = PREPARED / "classes_final.json"
FINAL_MODEL = ROOT / "models" / "11_final_train" / "real" / "final.pt"

CHECK_100 = False
CHECK_N = 100

DEFAULT_ARCH = "mobilenet_v3_large"
RUN_UNTRAINED = True
UNTRAINED_PRETRAINED = True
IMAGE_COLUMN = "path"
IMAGE_SIZE = 224
RESIZE = 256
BATCH_SIZE = 64
NUM_WORKERS = 4
RANDOM_STATE = 42

TARGET_ACC = 0.90              
THRESHOLDS = tuple(np.round(np.arange(0.30, 0.90, 0.05), 2))
MIN_REAL_PER_CLASS = 10        
ERROR_EXAMPLES = 12
ALLOW_RERUN_TEST = False

TAG = "check100" if CHECK_100 else "real"
REPORTS = ROOT / "reports" / "12_final_eval" / TAG
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

REPORTS.mkdir(parents=True, exist_ok=True)

errors = []
warnings = []

# ============================================================
# 3. COMMON FUNCTIONS
# ============================================================

def set_seed(seed):
    """Fixes random seeds for reproducible runs."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_rgb(path):
    """Loads an image from a project-relative path as an RGB array."""

    with Image.open(ROOT / path) as img:
        return np.asarray(img.convert("RGB"))

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(REPORTS / filename, dpi=150)
    plt.close()

def sample_for_check(df):
    """Takes a small random part of a table for the quick check."""

    return df.sample(n=min(CHECK_N, len(df)), random_state=RANDOM_STATE).reset_index(drop=True)

# ============================================================
# 4. DATA
# ============================================================

def load_manifest():
    """Loads the final manifest: val and test tables of both sources, class list."""

    if not MANIFEST.exists():
        raise SystemExit(f"No {MANIFEST}. Run 07_prepare_real.py first.")

    df = pd.read_csv(MANIFEST)

    with open(CLASSES, encoding="utf-8") as f:
        class_to_idx = json.load(f)["class_to_idx"]
    classes = sorted(class_to_idx, key=class_to_idx.get)

    def part(split, source):
        return df[(df["split"] == split) & (df["source"] == source)].reset_index(drop=True)

    val_pv, val_real = part("val", "pv"), part("val", "real")
    test_pv, test_real = part("test", "pv"), part("test", "real")
    if val_pv.empty or val_real.empty or test_pv.empty or test_real.empty:
        raise SystemExit("Empty val or test split in the manifest.")

    if CHECK_100:
        val_pv, val_real = sample_for_check(val_pv), sample_for_check(val_real)
        test_pv, test_real = sample_for_check(test_pv), sample_for_check(test_real)
        warnings.append(f"CHECK_100: only {CHECK_N} images per table")
    return val_pv, val_real, test_pv, test_real, classes

class LeafDataset(Dataset):
    """Reads images from the given column of a table (project-relative paths)."""

    def __init__(self, df, column, transform):
        self.paths = df[column].tolist()
        self.labels = df["class_idx"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(ROOT / self.paths[index]) as img:
            image = img.convert("RGB")
        return self.transform(image), self.labels[index]

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(RESIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ============================================================
# 5. MODELS
# ============================================================

def build_model(arch, num_classes, pretrained):
    """Model with a new last layer (the same layers as in 10_experiments.py)."""

    model = models.get_model(arch, weights="DEFAULT" if pretrained else None)

    if arch.startswith("mobilenet_v3"):
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif arch.startswith("efficientnet"):
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise SystemExit(f"Unknown architecture: {arch}")
    return model.to(DEVICE)

def load_final(classes):
    """Loads the final trained model saved by 11_final_train.py."""

    if not FINAL_MODEL.exists():
        raise SystemExit(f"No {FINAL_MODEL}. Run 11_final_train.py first.")

    checkpoint = torch.load(FINAL_MODEL, map_location=DEVICE)
    if checkpoint["classes"] != classes:
        raise SystemExit("The classes in the checkpoint differ from classes_final.json.")

    arch = checkpoint.get("arch", DEFAULT_ARCH)
    model = build_model(arch, len(classes), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model, arch

def make_untrained(arch, num_classes):
    """The baseline from the task: the same architecture that was never trained on leaves."""

    set_seed(RANDOM_STATE)
    return build_model(arch, num_classes, pretrained=UNTRAINED_PRETRAINED)

@torch.no_grad()
def predict(model, df, column):
    """Predictions of a model on the images of one column. Returns one row per image."""

    model.eval()
    loader = DataLoader(
        LeafDataset(df, column, EVAL_TRANSFORM), batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0 if CHECK_100 else NUM_WORKERS, pin_memory=True,
    )

    y_pred, y_conf = [], []
    for images, _ in tqdm(loader, desc="Predict", leave=False):
        confidence, predicted = model(images.to(DEVICE)).softmax(dim=1).max(dim=1)
        y_pred += predicted.cpu().tolist()
        y_conf += confidence.cpu().tolist()

    result = pd.DataFrame({
        "path": df[column].tolist(),
        "true": df["class_idx"].tolist(),
        "pred": y_pred,
        "confidence": y_conf,
    })
    result["correct"] = result["true"] == result["pred"]
    return result

# ============================================================
# 6. METRICS AND THRESHOLD
# ============================================================

def summarize(pred, threshold):
    """Accuracy, macro-F1 (over the classes that are in the data) and what the threshold does."""

    present = sorted(pred["true"].unique())
    kept = pred[pred["confidence"] >= threshold]
    macro_f1 = f1_score(pred["true"], pred["pred"], labels=present, average="macro", zero_division=0)

    return {
        "images": len(pred),
        "accuracy": round(float(pred["correct"].mean()), 4),
        "macro_f1": round(float(macro_f1), 4),
        "coverage": round(len(kept) / len(pred), 4),
        "accuracy_on_kept": round(float(kept["correct"].mean()), 4) if len(kept) > 0 else np.nan,
    }

def coverage_table(pred, thresholds):
    """Share of images that get an answer and accuracy of these answers, for every threshold."""

    rows = []
    for threshold in thresholds:
        kept = pred[pred["confidence"] >= threshold]
        rows.append({
            "threshold": round(float(threshold), 3),
            "coverage": round(len(kept) / len(pred), 4),
            "accuracy_on_kept": round(float(kept["correct"].mean()), 4) if len(kept) > 0 else np.nan,
        })
    return pd.DataFrame(rows)

def choose_threshold(pred):
    """The lowest threshold that keeps TARGET_ACC on real val, so the model answers as often as possible."""

    table = coverage_table(pred, THRESHOLDS)
    good = table[table["accuracy_on_kept"] >= TARGET_ACC]

    if good.empty:
        warnings.append(f"No threshold gives accuracy {TARGET_ACC} on real val: the highest one is used")
        return float(THRESHOLDS[-1]), table
    return float(good["threshold"].min()), table

def reliable_classes(real_pred):
    """Classes with enough real test images to trust their numbers."""

    counts = real_pred["true"].value_counts()
    return sorted(int(c) for c in counts[counts >= MIN_REAL_PER_CLASS].index)

# ============================================================
# 7. TEST (ONE RUN)
# ============================================================

def run_test(models_, test_pv, test_real):
    """Predictions of every model on both test tables.

    They are saved after the first run and reused later, so the test split is not used twice."""

    preds, reused = {}, False

    for name, model in models_.items():
        for data, df in (("pv_test", test_pv), ("real_test", test_real)):
            saved = REPORTS / f"pred_{data}_{name}.csv"
            if saved.exists() and not ALLOW_RERUN_TEST:
                preds[(data, name)] = pd.read_csv(saved)
                reused = True
                continue

            pred = predict(model, df, IMAGE_COLUMN)
            pred.to_csv(saved, index=False)
            preds[(data, name)] = pred

    if reused:
        warnings.append("The test split was already used: the saved predictions are shown, nothing is run again")
    return preds

def build_results(preds, classes, threshold):
    """PlantVillage test, real test and real test on the classes that were in the first real test."""

    rows = []

    for (data, name), pred in preds.items():
        row = {"data": data, "model": name, **summarize(pred, threshold)}

        if data == "real_test":
            reliable = reliable_classes(pred)
            part = pred[pred["true"].isin(reliable)]
            row["macro_f1_reliable"] = round(float(
                f1_score(part["true"], part["pred"], labels=reliable, average="macro", zero_division=0)
            ), 4) if len(part) > 0 else np.nan
        rows.append(row)

    for model_name in set(name for _, name in preds.keys()):
        overall = summarize_overall(
            [
                preds[("pv_test", model_name)],
                preds[("real_test", model_name)],
                ],
                threshold,
        )
        
        rows.append({
            "data": "overall_test",
            "model": model_name,
            **overall,
            })
    return pd.DataFrame(rows)

def summarize_overall(predictions, threshold):
    """An overall result based on several samples at once."""

    merged = pd.concat(predictions, ignore_index=True)
    present = sorted(merged["true"].unique())
    macro_f1 = f1_score(
        merged["true"],
        merged["pred"],
        labels=present,
        average="macro",
        zero_division=0,
    )

    kept = merged[merged["confidence"] >= threshold]
    return {
        "images": len(merged),
        "accuracy": round(float(merged["correct"].mean()), 4),
        "macro_f1": round(float(macro_f1), 4),
        "coverage": round(len(kept) / len(merged), 4),
        "accuracy_on_kept": round(float(kept["correct"].mean()), 4)
        if len(kept) > 0
        else np.nan,
    }

# ============================================================
# 8. REPORTS
# ============================================================

def save_class_table(pred, classes, reliable):
    """Precision, recall and F1 of every class on the real test (weakest first)."""

    present = sorted(pred["true"].unique())
    precision, recall, f1, support = precision_recall_fscore_support(
        pred["true"], pred["pred"], labels=present, zero_division=0
    )
    table = pd.DataFrame({
        "class": [classes[i] for i in present],
        "precision": precision, "recall": recall, "f1": f1, "support": support,
        "reliable": [i in reliable for i in present],
    }).round(4).sort_values("f1")
    table.to_csv(REPORTS / "real_class_metrics.csv", index=False)

    print("\nReal test, metrics by class (weakest first):")
    print(table.to_string(index=False))

def save_confusion(pred, classes):
    """Confusion matrix of the trained model on the real test (share of the true class)."""

    matrix = confusion_matrix(pred["true"], pred["pred"], labels=list(range(len(classes))))
    pd.DataFrame(matrix, index=classes, columns=classes).to_csv(REPORTS / "real_confusion_matrix.csv")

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
    ax.set_title("Real test: confusion matrix (share of the true class)")
    fig.colorbar(image, ax=ax, fraction=0.04)
    save_plot("real_confusion_matrix.png")

def save_confidence_curve(pred, threshold):
    """Coverage and accuracy of the answers on the real test for every threshold."""

    steps = np.linspace(0.3, 0.99, 24)
    table = coverage_table(pred, steps)
    table.to_csv(REPORTS / "real_confidence_curve.csv", index=False)

    plt.figure(figsize=(7, 4))
    plt.plot(table["threshold"], table["coverage"] * 100, label="coverage (answered images)")
    plt.plot(table["threshold"], table["accuracy_on_kept"] * 100, label="accuracy of the answers")
    plt.axvline(threshold, linestyle="--", color="gray", label=f"chosen threshold {threshold}")
    plt.xlabel("Confidence threshold")
    plt.ylabel("%")
    plt.title("Real test: what the threshold does")
    plt.legend()
    save_plot("real_confidence_curve.png")

def show_errors(pred, classes):
    """Most confident errors of the trained model on the real test: look at them by eye."""

    wrong = pred[~pred["correct"]].sort_values("confidence", ascending=False)
    wrong.to_csv(REPORTS / "real_errors_list.csv", index=False)
    if wrong.empty:
        print("\nNo errors on the real test to show.")
        return

    shown = wrong.head(ERROR_EXAMPLES)
    columns = 4
    rows = int(np.ceil(len(shown) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3 * columns, 3.3 * rows), squeeze=False)

    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, item) in zip(axes.flat, shown.iterrows()):
        ax.imshow(load_rgb(item["path"]))
        ax.set_title(
            f"true: {classes[item['true']]}\npred: {classes[item['pred']]} ({item['confidence']:.2f})",
            fontsize=6,
        )
    save_plot("real_error_examples.png")

def save_results_plot(results):
    """Macro-F1 of the trained and untrained model on every kind of data."""

    pivot = results.pivot(index="data", columns="model", values="macro_f1")
    pivot.plot(kind="bar", figsize=(max(6, 1.8 * len(pivot)), 4.5))
    plt.ylim(0, 1.0)
    plt.ylabel("Macro-F1")
    plt.title("Trained and untrained model")
    plt.xticks(rotation=20, ha="right")
    save_plot("results.png")

# ============================================================
# 9. MAIN
# ============================================================

def main():

    set_seed(RANDOM_STATE)

    print("Loading manifest...")
    val_pv, val_real, test_pv, test_real, classes = load_manifest()

    if DEVICE.type == "cpu":
        warnings.append("CUDA is not available, running on CPU")

    print(f"\nDevice: {DEVICE}, classes: {len(classes)}")
    print(f"Val: PV {len(val_pv)}, real {len(val_real)}. Test: PV {len(test_pv)}, real {len(test_real)}")

    final, arch = load_final(classes)
    both = {"trained": final}
    if RUN_UNTRAINED:
        both["untrained"] = make_untrained(arch, len(classes))

    print("\n1. Threshold on real val")
    val_pred = predict(final, val_real, IMAGE_COLUMN)
    threshold, table = choose_threshold(val_pred)
    table.to_csv(REPORTS / "val_thresholds.csv", index=False)

    print(table.to_string(index=False))
    print(f"\nChosen threshold: {threshold} (lowest with accuracy >= {TARGET_ACC} on real val)")
    with open(REPORTS / "threshold.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": threshold, "target_accuracy": TARGET_ACC, "image_size": IMAGE_SIZE, "resize": RESIZE}, f, indent=2)

    pv_val_pred = predict(final, val_pv, IMAGE_COLUMN)
    pv_kept = float((pv_val_pred["confidence"] >= threshold).mean() * 100)
    print(f"On PlantVillage val the same threshold keeps {pv_kept:.1f}% of images")

    print("\n2. Test (one run)")
    preds = run_test(both, test_pv, test_real)

    print("\n3. Results")
    results = build_results(preds, classes, threshold)
    results.to_csv(REPORTS / "results.csv", index=False)
    print(results.to_string(index=False))

    overall_row = results[
        (results["data"] == "overall_test")
        & (results["model"] == "trained")
        ]
    if not overall_row.empty:
        print(
            f"\nOVERALL TEST MACRO-F1: "
            f"{overall_row.iloc[0]['macro_f1']:.4f}"
            )
    real_row = results[
        (results["data"] == "real_test")
        & (results["model"] == "trained")
        ]
    if not real_row.empty:
        print(
            f"REAL TEST MACRO-F1: "
            f"{real_row.iloc[0]['macro_f1']:.4f}"
            )

    print("\n4. Real test reports")
    real_pred = preds[("real_test", "trained")]
    reliable = reliable_classes(real_pred)
    save_class_table(real_pred, classes, reliable)
    save_confusion(real_pred, classes)
    save_confidence_curve(real_pred, threshold)
    show_errors(real_pred, classes)
    save_results_plot(results)

    print("=" * 50)

    for warning in warnings:
        print("WARNING:", warning)
    if errors:
        raise SystemExit("CRITICAL PROBLEMS:\n" + "\n".join(errors))

    print(
        f"Final evaluation completed. Threshold {threshold}. Warnings: {len(warnings)}. "
        f"Reports in {REPORTS}"
    )

if __name__ == "__main__":
    main()