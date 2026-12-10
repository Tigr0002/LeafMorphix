"""04_preparation.py Builds leak-free train/val/test splits and manifests for PlantVillage and DTD."""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
import json

import numpy as np
import pandas as pd

# ============================================================
# 2. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
CLEANED = ROOT / "data" / "cleaned"
PREPARED = ROOT / "data" / "prepared"
INTERIM = ROOT / "data" / "interim"
REPORTS = ROOT / "reports" / "04_preparation"

PV_CROPS = ("Apple", "Corn", "Potato", "Tomato", "Grape")

SPLITS = ("train", "val", "test")
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
RANDOM_STATE = 42

MIN_BG_SIDE = 150
MIN_PER_SPLIT = 10   

PREPARED.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

errors = []
warnings = []

# ============================================================
# 3. COMMON FUNCTIONS
# ============================================================

def load_cleaned(filename):
    """Loads a cleaning report (images that were copied to cleaned_v)."""

    df = pd.read_csv(INTERIM / filename)
    return df.dropna(subset=["path", "cleaned_path", "label"]).reset_index(drop=True)

def to_relative(path):
    """Stores paths relative to the project root, so the manifest is portable."""

    return Path(path).relative_to(ROOT).as_posix()

def assign_splits(df):
    """Assigns every group of images to one split, separately inside each class.

    All images of one group always go to the same split, so near-duplicates
    can not leak from train to val/test. Within a class the split sizes
    follow RATIOS as closely as the group sizes allow."""

    rng = np.random.default_rng(RANDOM_STATE)
    split_of_group = {}

    for label, part in df.groupby("label"):
        sizes = part.groupby("group").size()
        order = rng.permutation(len(sizes))
        order = sorted(order, key=lambda i: -sizes.iloc[i])

        total = sizes.sum()
        target = {s: total * RATIOS[s] for s in SPLITS}
        current = {s: 0 for s in SPLITS}

        for i in order:
            best = max(SPLITS, key=lambda s: (target[s] - current[s]) / target[s])
            split_of_group[(label, sizes.index[i])] = best
            current[best] += int(sizes.iloc[i])

    keys = list(zip(df["label"], df["group"]))
    return pd.Series([split_of_group[k] for k in keys], index=df.index)


def split_table(df):
    """Image counts per class and split (with shares of each split)."""

    table = df.pivot_table(index="label", columns="split", values="path", aggfunc="count", fill_value=0)
    table = table.reindex(columns=list(SPLITS), fill_value=0)
    table["total"] = table.sum(axis=1)
    for s in SPLITS:
        table[f"{s}_%"] = (table[s] / table["total"] * 100).round(1)
    return table

# ============================================================
# 4. PLANTVILLAGE PREPARATION
# ============================================================

def attach_groups(df):
    """Adds the duplicate group id from the EDA report.

    Images that were not hashed get their own single-image group."""

    path = INTERIM / "eda_duplicate_groups.csv"
    df["group"] = [f"single_{i}" for i in range(len(df))]

    if not path.exists():
        warnings.append("No eda_duplicate_groups.csv: split is NOT protected from duplicates")
        df["group_size"] = 1
        return df

    groups = pd.read_csv(path)[["path", "group_id", "group_size"]]
    df = df.merge(groups, on="path", how="left")

    known = df["group_id"].notna()
    df.loc[known, "group"] = "dup_" + df.loc[known, "group_id"].astype(int).astype(str)
    df["group_size"] = df["group_size"].fillna(1).astype(int)

    missing = int((~known).sum())
    if missing > 0:
        warnings.append(f"PlantVillage: {missing} images not found in duplicate report")
    return df.drop(columns="group_id")

def drop_mixed_groups(df):
    """Removes duplicate groups that contain different classes (label noise)."""

    n_labels = df.groupby("group")["label"].transform("nunique")
    mixed = df[n_labels > 1]

    if len(mixed) > 0:
        mixed.to_csv(REPORTS / "prep_dropped_mixed_groups.csv", index=False)
        warnings.append(
            f"PlantVillage: dropped {len(mixed)} images from "
            f"{mixed['group'].nunique()} groups with different classes"
        )
    return df[n_labels == 1].copy()

def prepare_plantvillage():
    """Builds the PlantVillage manifest with class ids and splits."""

    df = load_cleaned("cleaning_plantvillage.csv")
    df = attach_groups(df)
    df = drop_mixed_groups(df)

    classes = sorted(df["label"].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    crop_of_class = {c: next(k for k in PV_CROPS if c.startswith(k)) for c in classes}

    df["class_idx"] = df["label"].map(class_to_idx)
    df["crop"] = df["label"].map(crop_of_class)
    df["split"] = assign_splits(df)

    leaked = df.groupby("group")["split"].nunique()
    if (leaked > 1).any():
        errors.append(f"PlantVillage: {int((leaked > 1).sum())} groups are in several splits")

    table = split_table(df)
    for label in classes:
        for s in SPLITS:
            if table.loc[label, s] < MIN_PER_SPLIT:
                warnings.append(f"{label}: only {table.loc[label, s]} images in {s}")

    print("\nPlantVillage split (images per class):")
    print(table.to_string())
    print(f"\nTotal: {len(df)} images, {len(classes)} classes")
    print(df["split"].value_counts().reindex(SPLITS).to_string())
    print(f"Duplicate groups with 2+ images: {int((df.groupby('group').size() > 1).sum())}")

    train_counts = df[df["split"] == "train"]["label"].value_counts()
    weights = {
        c: float(len(df[df["split"] == "train"]) / (len(classes) * train_counts[c]))
        for c in classes
    }

    with open(PREPARED / "classes.json", "w", encoding="utf-8") as f:
        json.dump(
            {"class_to_idx": class_to_idx, "crop_of_class": crop_of_class, "class_weights_train": weights},
            f, indent=2, ensure_ascii=False,
        )
    table.to_csv(REPORTS / "prep_split_summary.csv")

    manifest = df[["cleaned_path", "label", "class_idx", "crop", "group", "split"]].copy()
    manifest["path"] = manifest.pop("cleaned_path").map(to_relative)
    manifest = manifest[["path", "label", "class_idx", "crop", "group", "split"]]
    manifest.to_csv(PREPARED / "pv_manifest.csv", index=False)
    return manifest

# ============================================================
# 5. DTD PREPARATION
# ============================================================

def prepare_dtd():
    """Builds the DTD background manifest with splits.

    Backgrounds are split too, so a texture used for a test image
    never appears in the train images."""

    df = load_cleaned("cleaning_dtd.csv")

    df["min_side"] = df[["w", "h"]].min(axis=1)
    small = df["min_side"] < MIN_BG_SIDE
    if small.any():
        warnings.append(f"DTD: {int(small.sum())} images smaller than {MIN_BG_SIDE}px are excluded")
    df = df[~small].copy()

    df["group"] = df["path"]
    df["split"] = assign_splits(df)

    table = split_table(df)
    
    for label in table.index:
        for s in SPLITS:
            if table.loc[label, s] == 0:
                errors.append(f"DTD: category {label} has no images in {s}")

    print("\nDTD split (images per category):")
    print(table.to_string())
    print(f"\nTotal backgrounds: {len(df)}")

    manifest = pd.DataFrame({
        "path": df["cleaned_path"].map(to_relative),
        "label": df["label"],
        "w": df["w"].astype(int),
        "h": df["h"].astype(int),
        "split": df["split"],
    })
    manifest.to_csv(PREPARED / "dtd_manifest.csv", index=False)
    return manifest

# ============================================================
# 6. MAIN
# ============================================================

def main():

    print("1. PlantVillage preparation")
    prepare_plantvillage()

    print("\n2. DTD preparation")
    prepare_dtd()

    print("=" * 50)

    for warning in warnings:
        print("WARNING:", warning)
    if errors:
        raise SystemExit("CRITICAL PROBLEMS:\n" + "\n".join(errors))

    print(
        f"Preparation completed. Warnings: {len(warnings)}. "
        f"Manifests in {PREPARED}"
    )

if __name__ == "__main__":
    main()