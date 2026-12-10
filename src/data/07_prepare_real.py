"""07_prepare_real.py Splits real photos into train/val/test (by duplicate groups) and adds them to the PlantVillage manifest."""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# ============================================================
# 2. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "data" / "prepared"
REAL_MANIFEST = ROOT / "data" / "real_test" / "real_test_manifest.csv"
PV_MANIFEST = PREPARED / "pv_final_manifest.csv"
OUTPUT = PREPARED / "final_manifest.csv"
REPORTS = ROOT / "reports" / "07_real"
CLASSES_FINAL = PREPARED / "classes_final.json"

PV_CROPS = ("Apple", "Corn", "Potato", "Tomato", "Grape")
MERGED = "Tomato___Early_blight_Target_spot"
MERGE = {"Tomato___Early_blight": MERGED, "Tomato___Target_Spot": MERGED}

TEST_PER_CLASS = 20                 
RATIOS = {"train": 0.85, "val": 0.15}   
PHASH_THRESHOLD = 4                 
MIN_PER_SPLIT = 5
RANDOM_STATE = 42

REPORTS.mkdir(parents=True, exist_ok=True)

errors = []
warnings = []

# ============================================================
# 3. PERCEPTUAL HASH AND DUPLICATE GROUPS (the same idea as in 02_eda.py)
# ============================================================

class BKTree:
    def __init__(self):
        self.root = None

    @staticmethod
    def distance(a, b):
        return (a ^ b).bit_count()

    def add(self, value, index):
        if self.root is None:
            self.root = [value, [index], {}]
            return
        node = self.root

        while True:
            distance = self.distance(value, node[0])
            if distance == 0:
                node[1].append(index)
                return
            if distance not in node[2]:
                node[2][distance] = [value, [index], {}]
                return
            node = node[2][distance]

    def search(self, value, threshold):
        if self.root is None:
            return []

        results = []
        stack = [self.root]

        while stack:
            node = stack.pop()
            distance = self.distance(value, node[0])
            if distance <= threshold:
                results.extend(node[1])

            for edge, child in node[2].items():
                if distance - threshold <= edge <= distance + threshold:
                    stack.append(child)
        return results


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self.parent[root_b] = root_a

def phash(path):
    """64-bit perceptual hash (32x32 gray, DCT, 8x8 low frequencies against their median)."""

    with Image.open(ROOT / path) as img:
        small = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)

    low = cv2.dct(np.ascontiguousarray(small))[:8, :8]
    bits = (low > np.median(low)).flatten()
    return int(np.packbits(bits).tobytes().hex(), 16)

def hash_all(paths, desc):
    """Returns {row index: hash}. Images that cannot be read are skipped."""

    hashes, failed = {}, 0
    for index, path in enumerate(tqdm(paths, desc=desc)):
        try:
            hashes[index] = phash(path)
        except Exception:
            failed += 1

    if failed > 0:
        warnings.append(f"{desc}: {failed} images could not be hashed")
    return hashes

# ============================================================
# 4. LOADING
# ============================================================

def load_real(class_to_idx):
    """Loads the real-photo manifest and checks labels and files."""

    if not REAL_MANIFEST.exists():
        raise SystemExit(f"No {REAL_MANIFEST}.")

    df = pd.read_csv(REAL_MANIFEST).dropna(subset=["path", "label"]).reset_index(drop=True)
    df["label"] = df["label"].replace({"Tomato___Early_blight_Target_spot": "Tomato___Target_Spot"})

    unknown = sorted(set(df["label"]) - set(class_to_idx))
    if unknown:
        raise SystemExit(f"Labels that are not PlantVillage classes: {unknown}")

    missing = df["path"].map(lambda p: not (ROOT / p).exists())
    if missing.any():
        raise SystemExit(f"{int(missing.sum())} files from the real manifest are missing on disk")

    df["class_idx"] = df["label"].map(class_to_idx)
    df["crop"] = df["label"].map(lambda c: next(k for k in PV_CROPS if c.startswith(k)))
    return df

# ============================================================
# 5. CLEANING OF REAL PHOTOS
# ============================================================

def drop_pv_copies(real, pv):
    """Removes real photos that are (near) copies of PlantVillage images: they are not real."""

    pv_hashes = hash_all(pv["original_path"].tolist(), "PlantVillage hashes")
    tree = BKTree()
    for index, value in pv_hashes.items():
        tree.add(value, index)

    real_hashes = hash_all(real["path"].tolist(), "Real hashes")
    copies = [i for i, value in real_hashes.items() if tree.search(value, PHASH_THRESHOLD)]

    print(f"\nReal photos that are copies of PlantVillage images: {len(copies)}")
    if copies:
        real.loc[copies].to_csv(REPORTS / "dropped_pv_copies.csv", index=False)
        by_class = real.loc[copies, "label"].value_counts()
        print(by_class.to_string())

    real = real.drop(index=copies)
    kept_hashes = {i: h for i, h in real_hashes.items() if i not in set(copies)}
    return real, kept_hashes

def add_groups(real, hashes):
    """Duplicate groups among real photos (a group never goes to two splits).

    Images that could not be hashed get their own group."""

    indices = list(real.index)
    position = {index: i for i, index in enumerate(indices)}
    groups = UnionFind(len(indices))
    tree = BKTree()

    for index in tqdm(indices, desc="Real duplicate groups"):
        if index not in hashes:
            continue
        for match in tree.search(hashes[index], PHASH_THRESHOLD):
            groups.union(position[index], position[match])
        tree.add(hashes[index], index)

    real = real.copy()
    real["group"] = ["real_" + str(groups.find(position[i])) for i in indices]
    return real

def drop_mixed_groups(real):
    """Removes duplicate groups that contain different classes (label noise)."""

    n_labels = real.groupby("group")["label"].transform("nunique")
    mixed = real[n_labels > 1]

    if len(mixed) > 0:
        mixed.to_csv(REPORTS / "dropped_mixed_groups.csv", index=False)
        warnings.append(f"Dropped {len(mixed)} real images from {mixed['group'].nunique()} groups with different classes")
    return real[n_labels == 1].copy()

# ============================================================
# 6. SPLITS
# ============================================================

def pick_test(real):
    """Fixed real test: TEST_PER_CLASS images per class, whole groups only."""

    rng = np.random.default_rng(RANDOM_STATE)
    test_groups = set()

    for label, part in real.groupby("label"):
        sizes = part.groupby("group").size()
        count = 0

        for i in rng.permutation(len(sizes)):
            if count >= TEST_PER_CLASS:
                break
            if count + int(sizes.iloc[i]) > TEST_PER_CLASS:
                continue
            test_groups.add(sizes.index[i])
            count += int(sizes.iloc[i])

        if count < TEST_PER_CLASS:
            warnings.append(f"{label}: only {count} images in the real test")
    return test_groups

def assign_train_val(rest):
    """Splits the remaining groups into train and val inside every class (same idea as 04_preparation.py)."""

    rng = np.random.default_rng(RANDOM_STATE)
    split_of_group = {}

    for label, part in rest.groupby("label"):
        sizes = part.groupby("group").size()
        order = sorted(rng.permutation(len(sizes)), key=lambda i: -sizes.iloc[i])

        total = sizes.sum()
        target = {s: total * RATIOS[s] for s in RATIOS}
        current = {s: 0 for s in RATIOS}

        for i in order:
            best = max(RATIOS, key=lambda s: (target[s] - current[s]) / target[s])
            split_of_group[sizes.index[i]] = best
            current[best] += int(sizes.iloc[i])

    return rest["group"].map(split_of_group)

def split_real(real):
    """Adds the split column to real photos: test, then train and val."""

    test_groups = pick_test(real)
    real = real.copy()
    real["split"] = "test"

    rest = real[~real["group"].isin(test_groups)]
    real.loc[~real["group"].isin(test_groups), "split"] = assign_train_val(rest)

    leaked = real.groupby("group")["split"].nunique()
    if (leaked > 1).any():
        errors.append(f"{int((leaked > 1).sum())} real groups are in several splits")
    return real

# ============================================================
# 7. REPORTS AND MANIFEST
# ============================================================

def report(real):
    """Image counts per class and split."""

    table = real.pivot_table(index="label", columns="split", values="path", aggfunc="count", fill_value=0)
    table = table.reindex(columns=["train", "val", "test"], fill_value=0)
    table["total"] = table.sum(axis=1)
    table.to_csv(REPORTS / "real_split_summary.csv")

    print("\nReal photos by class and split:")
    print(table.to_string())
    print(f"\nTotal: {len(real)} images")
    print(real["split"].value_counts().reindex(["train", "val", "test"]).to_string())

    for label in table.index:
        for s in ("train", "val"):
            if table.loc[label, s] < MIN_PER_SPLIT:
                warnings.append(f"{label}: only {table.loc[label, s]} real images in {s}")

def build_manifest(real, pv):
    """PlantVillage rows (source=pv) and real rows (source=real) in one table with the same columns."""

    pv = pv.copy()
    pv["source"] = "pv"

    real_rows = pd.DataFrame({
        "path": real["path"],
        "label": real["label"],
        "class_idx": real["class_idx"],
        "crop": real["crop"],
        "group": real["group"],
        "split": real["split"],
        "bg_replaced": False,
        "bg_path": None,
        "bg_label": None,
        "original_path": real["path"],
        "source": "real",
    })

    manifest = pd.concat([pv, real_rows[pv.columns]], ignore_index=True)

    manifest["label"] = manifest["label"].replace(MERGE)
    classes = sorted(manifest["label"].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    manifest["class_idx"] = manifest["label"].map(class_to_idx)

    crop_of_class = manifest.groupby("label")["crop"].first().to_dict()
    with open(CLASSES_FINAL, "w", encoding="utf-8") as f:
        json.dump({"class_to_idx": class_to_idx, "crop_of_class": crop_of_class}, f, indent=2, ensure_ascii=False)
        
    manifest.to_csv(OUTPUT, index=False)
    return manifest

# ============================================================
# 8. MAIN
# ============================================================

def main():

    with open(PREPARED / "classes.json", encoding="utf-8") as f:
        class_to_idx = json.load(f)["class_to_idx"]

    pv = pd.read_csv(PV_MANIFEST)
    real = load_real(class_to_idx)
    print(f"PlantVillage: {len(pv)} images, real photos: {len(real)} ({real['label'].nunique()} classes)")

    print("\n1. Copies of PlantVillage among real photos")
    real, hashes = drop_pv_copies(real, pv)

    print("\n2. Duplicate groups among real photos")
    real = add_groups(real, hashes)
    print(f"Groups with 2+ images: {int((real.groupby('group').size() > 1).sum())}")
    real = drop_mixed_groups(real)

    print("\n3. Splits")
    real = split_real(real)
    report(real)

    print("\n4. Manifest")
    manifest = build_manifest(real, pv)
    print(manifest.groupby(["source", "split"]).size().to_string())

    classes_without_real = sorted(set(class_to_idx) - set(real["label"]))
    print(f"\nClasses without real photos ({len(classes_without_real)}): {classes_without_real}")

    print("=" * 50)

    for warning in warnings:
        print("WARNING:", warning)
    if errors:
        raise SystemExit("CRITICAL PROBLEMS:\n" + "\n".join(errors))

    print(f"Real preparation completed. Warnings: {len(warnings)}. Manifest {OUTPUT}, reports in {REPORTS}")

if __name__ == "__main__":
    main()