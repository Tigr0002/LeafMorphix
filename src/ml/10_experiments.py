"""10_experiments.py Compares training setups (real photos in train, augmentation) on the val splits."""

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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from tqdm import tqdm

# ============================================================
# 2. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "data" / "prepared"
MANIFEST = PREPARED / "final_manifest.csv"

CHECK_100 = False
CHECK_N = 100
CHECK_EPOCHS = 1

IMAGE_SIZE = 224
RESIZE = 256               
NUM_WORKERS = 4
RANDOM_STATE = 42

DEFAULTS = {
    "arch": "mobilenet_v3_large",
    "real_share": 0.0,
    "aug": "basic",
    "epochs": 8,
    "lr": 3e-4,
    "batch_size": 64,
    "seed": 42,
}

CONFIGS = {
    "pv_basic": {"real_share": 0.0, "aug": "basic"},
    "pv_strong": {"real_share": 0.0, "aug": "strong"},
    "real_basic": {"real_share": 0.2, "aug": "basic"},
    "real_strong": {"real_share": 0.2, "aug": "strong"},
}

RUN = ["real_strong", "real_basic", "pv_basic", "pv_strong"]

TAG = "check100" if CHECK_100 else "real"
MODELS = ROOT / "models" / "10_experiments" / TAG
REPORTS = ROOT / "reports" / "10_experiments" / TAG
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
    """Loads the final manifest and builds the train and the two val tables.

    val_pv keeps only the PlantVillage images whose background was replaced, so the
    same images can be shown twice: original and composed. val_real holds real photos.
    The test split is not loaded here: it is used only in 11_final_eval."""

    if not MANIFEST.exists():
        raise SystemExit(f"No {MANIFEST}. Run 06b_prepare_real.py first.")

    df = pd.read_csv(MANIFEST)
    df["bg_replaced"] = df["bg_replaced"].astype(bool)

    with open(PREPARED / "classes_final.json", encoding="utf-8") as f:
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
    """Reads original or composed images, or picks one of them at random (mixed).

    For real photos both columns point to the same file."""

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
    """Train loader. With real_share > 0 real photos make that share of every epoch.

    Real photos are only ~5% of train, so without the sampler the model hardly notices them."""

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

def run_experiment(name, config, train_df, val_pv, val_real, classes):
    """Trains one config and evaluates the last epoch on three val sets.

    The last epoch is used (no choice of the best one on val): the cosine
    schedule ends with a tiny learning rate, and no choice means no leak into val."""

    epochs = CHECK_EPOCHS if CHECK_100 else config["epochs"]
    set_seed(config["seed"])

    train_loader, n_train = make_train_loader(train_df, config)
    val_original = make_eval_loader(val_pv, "original", config["batch_size"])
    val_composed = make_eval_loader(val_pv, "composed", config["batch_size"])
    val_real_loader = make_eval_loader(val_real, "composed", config["batch_size"])
    print(f"  Train images per epoch: {n_train}")

    model = build_model(config["arch"], len(classes))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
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
        history.append({
            "train_loss": train_loss, "train_acc": train_acc,
            "orig_f1": orig_f1, "comp_f1": comp_f1, "real_acc": real_acc, "real_f1": real_f1,
        })

        print(
            f"  Epoch {epoch}/{epochs}: train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val macro-F1 PV original {orig_f1:.4f}, PV composed {comp_f1:.4f}, real {real_f1:.4f} (acc {real_acc:.4f})"
        )

    minutes = (time.time() - start) / 60
    pd.DataFrame(history).to_csv(REPORTS / f"history_{name}.csv", index_label="epoch")
    torch.save(
        {"state_dict": model.state_dict(), "classes": classes, "image_size": IMAGE_SIZE, "arch": config["arch"]},
        MODELS / f"{name}.pt",
    )

    return {
        "name": name,
        "arch": config["arch"],
        "real_share": config["real_share"],
        "aug": config["aug"],
        "epochs": epochs,
        "seed": config["seed"],
        "orig_acc": round(orig_acc, 4),
        "orig_f1": round(orig_f1, 4),
        "comp_acc": round(comp_acc, 4),
        "comp_f1": round(comp_f1, 4),
        "real_acc": round(real_acc, 4),
        "real_f1": round(real_f1, 4),
        "minutes": round(minutes, 1),
    }

# ============================================================
# 7. RESULTS TABLE
# ============================================================

def update_table(row):
    """Adds the run to results.csv (a run with the same name is replaced)."""

    path = REPORTS / "results.csv"
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()

    if not table.empty:
        table = table[table["name"] != row["name"]]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.to_csv(path, index=False)
    return table

def save_plot(table):
    """Macro-F1 on PlantVillage (two backgrounds) and on real photos."""

    x = np.arange(len(table))
    plt.figure(figsize=(max(6, 1.8 * len(table)), 4.5))
    plt.bar(x - 0.27, table["orig_f1"], width=0.27, label="PV, original background")
    plt.bar(x, table["comp_f1"], width=0.27, label="PV, DTD background")
    plt.bar(x + 0.27, table["real_f1"], width=0.27, label="real photos (val)")
    plt.xticks(x, table["name"], rotation=30, ha="right")
    plt.ylim(0.0, 1.0)
    plt.ylabel("Val macro-F1")
    plt.title("Real photos in train and augmentation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORTS / "results.png", dpi=150)
    plt.close()

# ============================================================
# 8. MAIN
# ============================================================

def main():

    unknown = [name for name in RUN if name not in CONFIGS]
    if unknown:
        raise SystemExit(f"No such configs: {unknown}")

    print("Loading manifest...")
    train_df, val_pv, val_real, classes = load_manifest()

    if DEVICE.type == "cpu":
        warnings.append("CUDA is not available, training on CPU")

    n_real = int((train_df["source"] == "real").sum())
    print(f"\nDevice: {DEVICE}")
    print(f"Train: {len(train_df)} (real: {n_real}), val PV (background replaced): {len(val_pv)}, val real: {len(val_real)}, classes: {len(classes)}")

    table = None
    for number, name in enumerate(RUN, start=1):
        config = {**DEFAULTS, **CONFIGS[name]}
        print(f"\n{number}/{len(RUN)}. {name}: {config}")
        table = update_table(run_experiment(name, config, train_df, val_pv, val_real, classes))

    print("\nResults (val macro-F1, last epoch):")
    print(table.sort_values("name").to_string(index=False))
    save_plot(table.sort_values("name"))

    print("=" * 50)

    for warning in warnings:
        print("WARNING:", warning)
    if errors:
        raise SystemExit("CRITICAL PROBLEMS:\n" + "\n".join(errors))

    print(
        f"Experiments completed. Warnings: {len(warnings)}. "
        f"Models in {MODELS}, reports in {REPORTS}"
    )

if __name__ == "__main__":
    main()