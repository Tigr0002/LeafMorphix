"""02_eda.py Exploratory Data Analysis (EDA) of PlantVillage and DTD datasets."""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# ============================================================
# 2. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
REPORTS = ROOT / "reports" / "02_eda"
PV_ROOT = RAW / "plantvillage"
DTD_ROOT = RAW / "dtd"

PV_CROPS = ("Apple", "Corn", "Potato", "Tomato", "Grape")
DTD_KEEP = (
    "bumpy", "blotchy", "cracked", "fibrous",
    "flecked", "freckled", "grooved", "marbled",
    "matted", "pitted", "porous", "stained",
    "stratified", "wrinkled", "woven", "knitted",
    "lined", "scaly"
)

PHASH_THRESHOLD = 4
CHECK_ROTATIONS = True     
CORNER_FRACTION = 0.1      
DARK_LEVEL = 30            
MIN_BG_SIDE = 150          
RANDOM_STATE = 42

INTERIM.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

# ============================================================
# 3. COMMON FUNCTIONS
# ============================================================

def load_inspection(filename):
    df = pd.read_csv(INTERIM / filename)
    valid = (df["ok"].astype(str).str.lower().isin(("true", "1", "yes")))
    return df[valid].dropna(subset=["path", "label"]).copy()

def load_rgb(path):
    with Image.open(path) as img:
        return img.convert("RGB")

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(REPORTS / filename, dpi=150)
    plt.close()

def show_samples(df, filename, samples_per_class=4):
    classes = sorted(df["label"].unique())

    fig, axes = plt.subplots(len(classes), samples_per_class, figsize=(2 * samples_per_class, len(classes) * 2.1), squeeze=False)
    for row, label in enumerate(classes):
        group = df[df["label"] == label]
        selected = group.sample(n=min(samples_per_class, len(group)), random_state=RANDOM_STATE)

        for col in range(samples_per_class):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(selected):
                path = selected.iloc[col]["path"]
                ax.imshow(load_rgb(path))
                if col == 0:
                    # set_ylabel is hidden by axis("off"), the title is not
                    ax.set_title(label, fontsize=8, loc="left")
    save_plot(filename)

# ============================================================
# 4. CLASS BALANCE
# ============================================================

def analyze_class_balance(df):
    counts = df["label"].value_counts().sort_index()
    counts.to_csv(REPORTS / "eda_class_balance.csv")
    counts.plot(kind="bar", figsize=(12, 5))

    plt.title("PlantVillage class balance")
    plt.xlabel("Class")
    plt.ylabel("Number of images")
    plt.xticks(rotation=90)
    save_plot("eda_class_balance.png")

    print("\nClass balance:")
    print(counts.to_string())
    print(f"\nSmallest: {counts.idxmin()} ({counts.min()}), biggest: {counts.idxmax()} ({counts.max()}), "
          f"ratio max/min = {counts.max() / counts.min():.1f}")

# ============================================================
# 5. DUPLICATE DETECTION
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

            low = distance - threshold
            high = distance + threshold
            for edge, child in node[2].items():
                if low <= edge <= high:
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
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a != root_b:
            self.parent[root_b] = root_a

def phash_variants(image):
    """64-bit perceptual hashes of an image: [original] or, with CHECK_ROTATIONS,
    the original and its 7 rotated/flipped versions (the original is always first).

    The hash is calculated by the same recipe as imagehash.phash (32x32 gray, DCT,
    8x8 low frequencies against their median). The 8 versions are made on the small
    32x32 picture, so it is cheap."""
    small = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    versions = [small]
    if CHECK_ROTATIONS:
        versions = []
        for base in (small, small[:, ::-1]):
            for turns in range(4):
                versions.append(np.rot90(base, turns))

    hashes = []
    for pixels in versions:
        low = cv2.dct(np.ascontiguousarray(pixels))[:8, :8]
        bits = (low > np.median(low)).flatten()
        hashes.append(int(np.packbits(bits).tobytes().hex(), 16))
    return hashes

def analyze_duplicates(df):
    df = df.reset_index(drop=True)
    tree = BKTree()
    groups = UnionFind(len(df))
    hashes = []
    failed = 0

    for index, path in enumerate(tqdm(df["path"], desc="Calculating pHash")):
        try:
            hashes.append((index, phash_variants(load_rgb(path))))
        except Exception as error:
            failed += 1
            if failed <= 3:
                print(f"WARNING: cannot hash {path}: {error}")

    for index, variants in tqdm(hashes, desc="Searching duplicates"):
        for match in tree.search(variants[0], PHASH_THRESHOLD):
            groups.union(index, match)
        for value in variants:
            tree.add(value, index)

    result = pd.DataFrame({
        "path": df["path"],
        "label": df["label"],
        "group_id": [groups.find(i) for i in range(len(df))]
    })
    result["group_size"] = result.groupby("group_id")["path"].transform("size")
    result.to_csv(INTERIM / "eda_duplicate_groups.csv", index=False)

    dup = result[result["group_size"] > 1]
    dup_groups = dup.groupby("group_id")
    mixed = int((dup_groups["label"].nunique() > 1).sum())

    print(f"\nHashing failed for {failed} images")
    print(f"Rotations/flips checked: {CHECK_ROTATIONS}, threshold: {PHASH_THRESHOLD} of 64 bits")
    print(f"Duplicate groups (2+ images): {dup['group_id'].nunique()}")
    print(f"Images in duplicate groups: {len(dup)} ({len(dup) / len(df) * 100:.1f}%)")
    print(f"Largest group: {int(result['group_size'].max())} images")
    print(f"Groups with images from DIFFERENT classes: {mixed}")

    names = df["path"].map(lambda p: Path(p).name)
    print(f"File names containing 'flip' or 'deg': {int(names.str.contains('flip|deg', case=False).sum())}")

    by_class = (dup.groupby("label").size() / df.groupby("label").size() * 100).dropna().sort_values(ascending=False)
    if not by_class.empty:
        print("\nShare of a class inside duplicate groups, % (top 10):")
        print(by_class.round(1).head(10).to_string())

# ============================================================
# 6. IMAGE AND BACKGROUND INSPECTION
# ============================================================

def analyze_background(df):
    results = []
    failed = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Checking backgrounds"):
        try:
            pixels = np.asarray(load_rgb(row["path"]))
        except Exception:
            failed += 1
            continue

        height, width = pixels.shape[:2]
        size = max(1, int(min(width, height) * CORNER_FRACTION))
        corners = np.concatenate([
            pixels[:size, :size].reshape(-1, 3),
            pixels[:size, -size:].reshape(-1, 3),
            pixels[-size:, :size].reshape(-1, 3),
            pixels[-size:, -size:].reshape(-1, 3)
        ])
        
        results.append({
            "path": row["path"],
            "label": row["label"],
            "dark_corner_pct": float((corners.max(axis=1) <= DARK_LEVEL).mean() * 100)
        })

    result = pd.DataFrame(results)
    result.to_csv(REPORTS / "eda_background.csv", index=False)

    summary = result.groupby("label").agg(
        mean_dark_corner_pct=("dark_corner_pct", "mean"),
        black_bg_images_pct=("dark_corner_pct", lambda s: (s > 50).mean() * 100)
    ).round(1).sort_values("black_bg_images_pct", ascending=False)
    summary.to_csv(REPORTS / "eda_background_summary.csv")

    print(f"\nFailed to read: {failed}")
    print("\nDark corners by class (black_bg_images_pct = share of images with a mostly black background):")
    print(summary.to_string())

# ============================================================
# 7. DTD INSPECTION
# ============================================================

def analyze_dtd(df):
    df = df[df["label"].isin(DTD_KEEP)].copy()
    df["min_side"] = df[["w", "h"]].min(axis=1)

    counts = df["label"].value_counts().sort_index()
    counts.to_csv(REPORTS / "eda_dtd_counts.csv")
    
    dimensions = df.groupby("label").agg(
        images=("path", "count"),
        mean_width=("w", "mean"),
        mean_height=("h", "mean"),
        small_images=("min_side", lambda s: int((s < MIN_BG_SIDE).sum()))
    )
    dimensions.to_csv(REPORTS / "eda_dtd_dimensions.csv")

    print("\nDTD category counts:")
    print(counts.to_string())
    print(f"\nDTD images with the shorter side < {MIN_BG_SIDE}px: {int(dimensions['small_images'].sum())}")

    show_samples(df, "eda_dtd_samples.png", samples_per_class=3)

# ============================================================
# 8. MAIN
# ============================================================

def main():
    print("Loading inspection reports...")

    pv = load_inspection("inspection_plantvillage.csv")
    dtd = load_inspection("inspection_dtd.csv")

    pv = pv[pv["label"].str.startswith(PV_CROPS)].reset_index(drop=True)

    print(f"\nPlantVillage images: {len(pv)}")
    print(f"PlantVillage classes: {pv['label'].nunique()}")
    if pv.empty:
        raise SystemExit("No PlantVillage images left after the filter. Check the labels in the inspection CSV.")

    print("\n1. Class balance")
    analyze_class_balance(pv)

    print("\n2. Duplicate detection")
    analyze_duplicates(pv)

    print("\n3. Visual inspection")
    for crop in PV_CROPS:
        part = pv[pv["label"].str.startswith(crop)]
        if not part.empty:
            show_samples(part, f"eda_samples_{crop}.png", samples_per_class=6)

    print("\n4. Background inspection")
    analyze_background(pv)

    print("\n5. DTD inspection")
    analyze_dtd(dtd)

    print("\nEDA completed.")


if __name__ == "__main__":
    main()