"""08_baseline.py Trains the baseline MobileNetV3 on the prepared PlantVillage manifest."""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
import json
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

# ============================================================
# 2. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "data" / "prepared"

CHECK_100 = False         
CHECK_N = 100
CHECK_EPOCHS = 2

USE_COMPOSED = False       
IMAGE_SIZE = 224
BATCH_SIZE = 64
EPOCHS = 8
LEARNING_RATE = 3e-4
NUM_WORKERS = 4
RANDOM_STATE = 42

IMAGE_COLUMN = "path" if USE_COMPOSED else "original_path"
TAG = "check100" if CHECK_100 else "full"
MODELS = ROOT / "models" / "08_baseline" / TAG
REPORTS = ROOT / "reports" / "08_baseline" / TAG
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELS.mkdir(parents=True, exist_ok=True)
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

def load_manifest():
    """Loads the final manifest and the class list from classes.json."""

    path = PREPARED / "pv_final_manifest.csv"
    if not path.exists():
        raise SystemExit(f"No {path}. Run 06_compose_dtd.py first.")

    df = pd.read_csv(path)
    with open(PREPARED / "classes.json", encoding="utf-8") as f:
        class_to_idx = json.load(f)["class_to_idx"]

    classes = sorted(class_to_idx, key=class_to_idx.get)
    return df, classes

def sample_for_check(df):
    """Takes a small random part of a split for the quick check."""

    return df.sample(n=min(CHECK_N, len(df)), random_state=RANDOM_STATE).reset_index(drop=True)

# ============================================================
# 4. DATA
# ============================================================

class LeafDataset(Dataset):
    """Reads images by project-relative paths from the manifest."""

    def __init__(self, df, transform):
        self.paths = df[IMAGE_COLUMN].tolist()
        self.labels = df["class_idx"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(ROOT / self.paths[index]) as img:
            image = img.convert("RGB")
        return self.transform(image), self.labels[index]

def make_loaders(train_df, val_df):
    """Builds train and val loaders. Baseline augmentation is only a flip."""

    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        normalize,
    ])

    workers = 0 if CHECK_100 else NUM_WORKERS
    train_loader = DataLoader(
        LeafDataset(train_df, train_transform), batch_size=BATCH_SIZE,
        shuffle=True, num_workers=workers, pin_memory=True,
    )
    val_loader = DataLoader(
        LeafDataset(val_df, val_transform), batch_size=BATCH_SIZE,
        shuffle=False, num_workers=workers, pin_memory=True,
    )
    return train_loader, val_loader

# ============================================================
# 5. MODEL
# ============================================================

def build_model(num_classes):
    """MobileNetV3-Large with ImageNet weights and a new last layer."""

    model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model.to(DEVICE)

# ============================================================
# 6. TRAINING AND EVALUATION
# ============================================================

def train_epoch(model, loader, criterion, optimizer, scaler):
    """One pass over train. Returns mean loss and accuracy."""

    model.train()
    total_loss, correct, total = 0.0, 0, 0
    use_amp = DEVICE.type == "cuda"

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        with torch.autocast(device_type=DEVICE.type, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * len(labels)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += len(labels)
    return total_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader, criterion):
    """One pass over val. Returns loss, accuracy, macro-F1 and predictions."""

    model.eval()
    total_loss = 0.0
    y_true, y_pred, y_conf = [], [], []

    for images, labels in tqdm(loader, desc="Val", leave=False):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        total_loss += criterion(outputs, labels).item() * len(labels)

        confidence, predicted = outputs.softmax(dim=1).max(dim=1)
        y_true += labels.tolist()
        y_pred += predicted.tolist()
        y_conf += confidence.tolist()

    accuracy = float(np.mean(np.array(y_true) == np.array(y_pred)))
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return total_loss / len(y_true), accuracy, macro_f1, y_pred, y_conf

# ============================================================
# 7. REPORTS
# ============================================================

def save_curves(history):
    """Loss, accuracy and macro-F1 by epoch."""

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"], label="val")
    axes[0].set_title("Loss")

    axes[1].plot(history["train_acc"], label="train")
    axes[1].plot(history["val_acc"], label="val")
    axes[1].set_title("Accuracy")

    axes[2].plot(history["val_macro_f1"], label="val")
    axes[2].set_title("Macro-F1")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
    plt.tight_layout()
    plt.savefig(REPORTS / "curves.png", dpi=150)
    plt.close()

def save_predictions(val_df, classes, y_pred, y_conf):
    """Val predictions for 08_error_analysis.py."""

    result = pd.DataFrame({
        "path": val_df[IMAGE_COLUMN],
        "true": val_df["label"],
        "pred": [classes[i] for i in y_pred],
        "confidence": y_conf,
    })
    result["correct"] = result["true"] == result["pred"]
    result.to_csv(REPORTS / "val_predictions.csv", index=False)

# ============================================================
# 8. MAIN
# ============================================================

def main():

    set_seed(RANDOM_STATE)
    epochs = CHECK_EPOCHS if CHECK_100 else EPOCHS

    print("Loading manifest...")
    df, classes = load_manifest()

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    if train_df.empty or val_df.empty:
        raise SystemExit("Empty train or val split in the manifest.")

    if CHECK_100:
        train_df = sample_for_check(train_df)
        val_df = sample_for_check(val_df)
        warnings.append(f"CHECK_100: only {CHECK_N} images per split, {epochs} epochs")

    if DEVICE.type == "cpu":
        warnings.append("CUDA is not available, training on CPU")

    print(f"\nDevice: {DEVICE}")
    print(f"Images: {'composed' if USE_COMPOSED else 'originals'}")
    print(f"Train: {len(train_df)}, val: {len(val_df)}, classes: {len(classes)}")

    train_loader, val_loader = make_loaders(train_df, val_df)
    model = build_model(len(classes))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")

    print("\nTraining")
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}
    best_f1 = -1.0
    best_epoch = 0
    start = time.time()

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scaler)
        val_loss, val_acc, val_f1, y_pred, y_conf = evaluate(model, val_loader, criterion)
        scheduler.step()

        for key, value in zip(history, (train_loss, train_acc, val_loss, val_acc, val_f1)):
            history[key].append(value)

        print(
            f"Epoch {epoch}/{epochs}: train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} macro-F1 {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_acc, best_loss = val_acc, val_loss
            torch.save(
                {"state_dict": model.state_dict(), "classes": classes, "image_size": IMAGE_SIZE},
                MODELS / "mobilenetv3.pt",
            )
            save_predictions(val_df, classes, y_pred, y_conf)

    minutes = (time.time() - start) / 60
    pd.DataFrame(history).to_csv(REPORTS / "history.csv", index_label="epoch")
    pd.DataFrame([{
        "model": "mobilenet_v3_large",
        "images": "composed" if USE_COMPOSED else "originals",
        "epochs": epochs,
        "best_epoch": best_epoch,
        "val_loss": round(best_loss, 4),
        "val_acc": round(best_acc, 4),
        "val_macro_f1": round(best_f1, 4),
        "minutes": round(minutes, 1),
    }]).to_csv(REPORTS / "summary.csv", index=False)

    print("=" * 50)

    for warning in warnings:
        print("WARNING:", warning)
    if errors:
        raise SystemExit("CRITICAL PROBLEMS:\n" + "\n".join(errors))

    print(
        f"Baseline completed. Best epoch {best_epoch}, val macro-F1 {best_f1:.4f}, "
        f"{minutes:.1f} min. Warnings: {len(warnings)}. "
        f"Model in {MODELS}, reports in {REPORTS}"
    )

if __name__ == "__main__":
    main()