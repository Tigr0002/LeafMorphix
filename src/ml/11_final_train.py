"""11_final_train.py Trains the final model with the best setup from 09 and saves it for 11 and the app."""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
import json
import random
import shutil
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from tqdm import tqdm

# ============================================================
# 2. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "data" / "prepared"

CHECK_100 = False
CHECK_N = 100
CHECK_EPOCHS = 1

MANIFEST = PREPARED / "final_manifest.csv"
CLASSES = PREPARED / "classes_final.json"

IMAGE_SIZE = 224
NUM_WORKERS = 4
RANDOM_STATE = 42
RESIZE = 256

CONFIG = {
    "arch": "mobilenet_v3_large",
    "real_share": 0.2,
    "aug": "strong",
    "epochs": 8,
    "lr": 3e-4,
    "batch_size": 64,
}

SEEDS = (42,)

TAG = "check100" if CHECK_100 else "real"
MODELS = ROOT / "models" / "11_final_train" / TAG
REPORTS = ROOT / "reports" / "11_final_train" / TAG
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
    """Loads the final manifest: train table and two val tables (PlantVillage and real photos).

    The test split is not loaded here: it is used only once, in 12_final_eval."""

    if not MANIFEST.exists():
        raise SystemExit(f"No {MANIFEST}. Run 07_prepare_real.py first.")

    df = pd.read_csv(MANIFEST)
    df["bg_replaced"] = df["bg_replaced"].astype(bool)

    with open(CLASSES, encoding="utf-8") as f:
        class_to_idx = json.load(f)["class_to_idx"]
    classes = sorted(class_to_idx, key=class_to_idx.get)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_pv = df[(df["split"] == "val") & (df["source"] == "pv") & df["bg_replaced"]].reset_index(drop=True)
    val_real = df[(df["split"] == "val") & (df["source"] == "real")].reset_index(drop=True)
    if train_df.empty or val_pv.empty or val_real.empty:
        raise SystemExit("Empty train or val split in the manifest.")

    if CHECK_100:
        train_df = train_df.sample(n=min(CHECK_N, len(train_df)), random_state=RANDOM_STATE).reset_index(drop=True)
        val_pv = val_pv.sample(n=min(CHECK_N, len(val_pv)), random_state=RANDOM_STATE).reset_index(drop=True)
        val_real = val_real.sample(n=min(CHECK_N, len(val_real)), random_state=RANDOM_STATE).reset_index(drop=True)
        warnings.append(f"CHECK_100: only {CHECK_N} images per split, {CHECK_EPOCHS} epoch(s)")
    return train_df, val_pv, val_real, classes

# ============================================================
# 4. DATA
# ============================================================

class LeafDataset(Dataset):
    """Reads original or composed images, or picks one of them at random (mixed)."""

    def __init__(self, df, transform, mode):
        self.original = df["original_path"].tolist()
        self.composed = df["path"].tolist()
        self.labels = df["class_idx"].tolist()
        self.transform = transform
        self.mode = mode

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        mode = random.choice(("original", "composed")) if self.mode == "mixed" else self.mode
        path = self.original[index] if mode == "original" else self.composed[index]

        with Image.open(ROOT / path) as img:
            image = img.convert("RGB")
        return self.transform(image), self.labels[index]

def make_transform(train, aug):
    """Evaluation: Resize + CenterCrop. Training: the chosen augmentation."""

    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    if not train:
        steps = [transforms.Resize(RESIZE), transforms.CenterCrop(IMAGE_SIZE)]
    elif aug == "strong":
        steps = [
            transforms.Resize(RESIZE),
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.4, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
        ]
    else:
        steps = [
            transforms.Resize(RESIZE),
            transforms.RandomCrop(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
        ]
    return transforms.Compose(steps + [transforms.ToTensor(), normalize])

def make_train_loader(df, config):
    """Train loader. With real_share > 0 real photos make that share of every epoch."""

    is_real = (df["source"] == "real").to_numpy()
    real_share = config["real_share"]

    if real_share == 0.0:
        df = df[~is_real].reset_index(drop=True)
        sampler = None
    else:
        n_real = int(is_real.sum())
        n_pv = len(df) - n_real
        if n_real == 0 or n_pv == 0:
            raise SystemExit("real_share > 0, but train has no real or no PlantVillage images.")

        weights = np.where(is_real, real_share / n_real, (1 - real_share) / n_pv)
        generator = torch.Generator().manual_seed(config["seed"])
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double), num_samples=len(df), replacement=True, generator=generator,
        )

    dataset = LeafDataset(df, make_transform(True, config["aug"]), "composed")
    loader = DataLoader(
        dataset, batch_size=config["batch_size"], shuffle=sampler is None, sampler=sampler,
        num_workers=0 if CHECK_100 else NUM_WORKERS, pin_memory=True,
    )
    return loader, len(df)

def make_eval_loader(df, mode, batch_size):
    return DataLoader(
        LeafDataset(df, make_transform(False, "basic"), mode), batch_size=batch_size, shuffle=False,
        num_workers=0 if CHECK_100 else NUM_WORKERS, pin_memory=True,
    )

# ============================================================
# 5. MODEL
# ============================================================

def build_model(arch, num_classes):
    """Pretrained ImageNet model with a new last layer."""

    model = models.get_model(arch, weights="DEFAULT")

    if arch.startswith("mobilenet_v3"):
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif arch.startswith("efficientnet"):
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise SystemExit(f"Unknown architecture: {arch}")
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
def evaluate(model, loader):
    """One pass over val. Returns accuracy and macro-F1 over the classes that are in the data."""

    model.eval()
    y_true, y_pred = [], []

    for images, labels in tqdm(loader, desc="Val", leave=False):
        outputs = model(images.to(DEVICE))
        y_pred += outputs.argmax(1).cpu().tolist()
        y_true += labels.tolist()

    accuracy = float(np.mean(np.array(y_true) == np.array(y_pred)))
    present = sorted(set(y_true))
    macro_f1 = f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
    return accuracy, macro_f1

@torch.no_grad()
def evaluate_combined(model, loaders):
    """Macro-F1 calculated on the union of several validation sets."""
    
    model.eval()
    y_true, y_pred = [], []

    for loader in loaders:
        for images, labels in loader:
            outputs = model(images.to(DEVICE))
            y_pred += outputs.argmax(1).cpu().tolist()
            y_true += labels.tolist()

    present = sorted(set(y_true))
    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=present,
        average="macro",
        zero_division=0,
    )

    accuracy = float(np.mean(np.array(y_true) == np.array(y_pred)))
    return accuracy, macro_f1

def train_final(seed, train_df, val_pv, val_real, classes):
    """Trains one model with the chosen setup and saves the LAST epoch.

    The last epoch is used (no choice of the best one on val), like in 10:
    the cosine schedule ends with a tiny learning rate, and val stays clean
    for choosing the threshold in 12_final_eval."""

    epochs = CHECK_EPOCHS if CHECK_100 else CONFIG["epochs"]
    set_seed(seed)

    train_loader, n_train = make_train_loader(train_df, {**CONFIG, "seed": seed})
    val_original = make_eval_loader(val_pv, "original", CONFIG["batch_size"])
    val_composed = make_eval_loader(val_pv, "composed", CONFIG["batch_size"])
    val_real_loader = make_eval_loader(val_real, "composed", CONFIG["batch_size"])
    print(f"  Train images per epoch: {n_train}")

    model = build_model(CONFIG["arch"], len(classes))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")

    history = []
    start = time.time()

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scaler)
        scheduler.step()

        orig_acc, orig_f1 = evaluate(model, val_original)
        comp_acc, comp_f1 = evaluate(model, val_composed)
        real_acc, real_f1 = evaluate(model, val_real_loader)
        overall_acc, overall_f1 = evaluate_combined(model, [val_composed, val_real_loader])
        history.append({
            "train_loss": train_loss, "train_acc": train_acc,
            "orig_acc": orig_acc, "orig_f1": orig_f1,
            "comp_acc": comp_acc, "comp_f1": comp_f1,
            "real_acc": real_acc, "real_f1": real_f1,
            "overall_acc": overall_acc, "overall_f1": overall_f1,
        })

        print(
            f"  Epoch {epoch}/{epochs}: train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"PV original F1 {orig_f1:.4f}, "
            f"PV composed F1 {comp_f1:.4f}, "
            f"real F1 {real_f1:.4f} (acc {real_acc:.4f}), "
            f"overall F1 {overall_f1:.4f}"
            )

    minutes = (time.time() - start) / 60
    pd.DataFrame(history).to_csv(REPORTS / f"history_seed{seed}.csv", index_label="epoch")
    save_curves(history, seed)

    destination = MODELS / f"final_seed{seed}.pt"
    torch.save(
        {
            "state_dict": model.state_dict(), "classes": classes, "image_size": IMAGE_SIZE, "resize": RESIZE,
            "arch": CONFIG["arch"], "real_share": CONFIG["real_share"], "aug": CONFIG["aug"], "seed": seed,
        },
        destination,
    )

    return {
        "seed": seed,
        "arch": CONFIG["arch"],
        "real_share": CONFIG["real_share"],
        "aug": CONFIG["aug"],
        "epochs": epochs,
        "train_acc": round(train_acc, 4),
        "orig_f1": round(orig_f1, 4),
        "comp_f1": round(comp_f1, 4),
        "real_acc": round(real_acc, 4),
        "real_f1": round(real_f1, 4),
        "overall_acc": round(overall_acc, 4),
        "overall_f1": round(overall_f1, 4),
        "minutes": round(minutes, 1),
    }

# ============================================================
# 7. REPORTS
# ============================================================

def save_curves(history, seed):
    """Loss, accuracy and macro-F1 by epoch."""

    table = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(table["train_loss"], label="train")
    axes[0].set_title("Train loss")

    axes[1].plot(table["train_acc"], label="train")
    axes[1].plot(table["orig_acc"], label="val original")
    axes[1].plot(table["comp_acc"], label="val composed")
    axes[1].plot(table["real_acc"], label="val real")
    axes[1].plot(table["overall_acc"], label="overall")
    axes[1].set_title("Accuracy")

    axes[2].plot(table["orig_f1"], label="val original")
    axes[2].plot(table["comp_f1"], label="val composed")
    axes[2].plot(table["real_f1"], label="val real")
    axes[2].plot(table["overall_f1"], label="overall")
    axes[2].set_title("Macro-F1")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
    plt.tight_layout()
    plt.savefig(REPORTS / f"curves_seed{seed}.png", dpi=150)
    plt.close()

def save_summary(rows):
    """One row per seed. With several seeds, prints the mean and the spread."""

    table = pd.DataFrame(rows)
    table.to_csv(REPORTS / "summary.csv", index=False)

    print("\nFinal results (last epoch, val):")
    print(table.to_string(index=False))

    if len(table) > 1:
        for column in ("orig_f1", "comp_f1", "real_f1"):
            print(f"{column}: mean {table[column].mean():.4f}, std {table[column].std():.4f}")

# ============================================================
# 8. MAIN
# ============================================================

def main():

    print("Loading manifest...")
    train_df, val_pv, val_real, classes = load_manifest()

    if DEVICE.type == "cpu":
        warnings.append("CUDA is not available, training on CPU")

    print(f"\nDevice: {DEVICE}")
    print(f"Setup: {CONFIG}")
    print(f"Seeds: {SEEDS}")
    print(
        f"Train: {len(train_df)} (real: {int((train_df['source'] == 'real').sum())}), "
        f"val PV: {len(val_pv)}, val real: {len(val_real)}, classes: {len(classes)}"
        )

    rows = []
    for number, seed in enumerate(SEEDS, start=1):
        print(f"\n{number}/{len(SEEDS)}. Seed {seed}")
        rows.append(train_final(seed, train_df, val_pv, val_real, classes))

    shutil.copy(MODELS / f"final_seed{SEEDS[0]}.pt", MODELS / "final.pt")
    save_summary(rows)

    if not (MODELS / "final.pt").exists():
        errors.append("final.pt was not saved")

    print("=" * 50)

    for warning in warnings:
        print("WARNING:", warning)
    if errors:
        raise SystemExit("CRITICAL PROBLEMS:\n" + "\n".join(errors))

    print(
        f"Final training completed. Warnings: {len(warnings)}. "
        f"Final model {MODELS / 'final.pt'}, reports in {REPORTS}"
    )

if __name__ == "__main__":
    main()