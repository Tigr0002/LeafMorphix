"""01_inspection.py Verifies the integrity and structure of raw datasets."""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
from collections import Counter

import pandas as pd
from PIL import Image
from tqdm import tqdm

# ============================================================
# 2. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"

INTERIM.mkdir(parents=True, exist_ok=True)

PV_CROPS = ("Apple", "Corn", "Potato", "Tomato", "Grape")
PV_CLASSES = {"Apple": 4, "Corn": 4, "Potato": 3, "Tomato": 10, "Grape": 4,}
DTD_KEEP = {
    "bumpy", "blotchy", "cracked", "fibrous", "flecked",
    "freckled", "grooved", "marbled", "matted", "pitted",
    "porous", "stained", "stratified", "wrinkled",
    "woven", "knitted", "lined", "scaly",
}

IMG_EXT = {".jpg", ".jpeg", ".png"}
PV_SIZE = (256, 256)

MIN_PER_CLASS = 100
MIN_BG_SIDE = 150

errors = []
warnings = []

# ============================================================
# 3. IMAGE VERIFICATION
# ============================================================

def check_image(path):
    """Checks whether an image can be opened and reads its properties."""

    result = {"ok": True, "w": None, "h": None, "mode": None,}
    try:
        with Image.open(path) as im:
            im.verify()

        with Image.open(path) as im:
            result["w"] = im.width
            result["h"] = im.height
            result["mode"] = im.mode
    except Exception:
        result["ok"] = False
    return result


def scan_folder(root):
    """Scans a folder and returns image information as a DataFrame."""

    all_files = [p for p in root.rglob("*") if p.is_file()]
    images = [p for p in all_files if p.suffix.lower() in IMG_EXT]
    not_images = [p for p in all_files if p.suffix.lower() not in IMG_EXT]
    rows = []

    for p in tqdm(images, desc=root.name, leave=False):
        row = check_image(p)
        row["path"] = str(p)
        row["label"] = p.parent.name
        row["ext"] = p.suffix
        rows.append(row)

    if len(not_images) > 0:
        warnings.append(f"{root.name}: non-images {len(not_images)}")
    return pd.DataFrame(rows)

# ============================================================
# 4. PLANTVILLAGE INSPECTION
# ============================================================

def inspect_plantvillage():
    """Checks PlantVillage classes, image counts, sizes and modes."""

    root = RAW / "plantvillage"
    if not root.exists():
        errors.append(f"No folder {root}")
        return None

    all_classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    our_classes = [c for c in all_classes if c.startswith(PV_CROPS)]

    print(
        f"\nTotal classes: {len(all_classes)}, "
        f"Our classes: {len(our_classes)}\n"
    )

    for crop, n_classes in PV_CLASSES.items():
        found = [c for c in our_classes if c.startswith(crop)]

        if len(found) == 0:
            errors.append(f"There is no {crop}")
        elif len(found) != n_classes:
            warnings.append(f"{crop}: classes {len(found)}, expected {n_classes}")

    frames = [scan_folder(root / c)for c in our_classes]
    df = pd.concat(frames, ignore_index=True)

    counts = df.groupby("label").size().sort_values()
    print(counts.to_string())

    for c in our_classes:
        n = counts.get(c, 0)
        if n == 0:
            errors.append(f"Class {c} is empty")
        elif n < MIN_PER_CLASS:
            warnings.append(f"Class {c}: Total {n} images")

    bad = df[~df["ok"]]
    good = df[df["ok"]]

    wrong_size = good[(good["w"] != PV_SIZE[0]) | (good["h"] != PV_SIZE[1])]
    wrong_mode = good[good["mode"] != "RGB"]

    if len(bad) > 0:
        warnings.append(f"Bad files: {len(bad)}")
    if len(wrong_size) > 0:
        warnings.append(f"Size is not {PV_SIZE}: {len(wrong_size)} files")
    if len(wrong_mode) > 0:
        warnings.append(f"Non-RGB mode: {len(wrong_mode)} files")

    print("\nExtensions:", dict(Counter(df["ext"])))
    return df

# ============================================================
# 5. DTD INSPECTION
# ============================================================

def inspect_dtd():
    """Checks DTD categories, selected textures and image sizes."""

    root = RAW / "dtd"
    if not root.exists():
        errors.append(f"No folder {root}")
        return None

    cats = sorted(d.name for d in root.iterdir() if d.is_dir())
    print(f"\nDTD Categories: {len(cats)}")

    missing = DTD_KEEP - set(cats)
    if missing:
        errors.append(f"DTD: no such categories: {sorted(missing)}")

    df = scan_folder(root)

    print("\nIn whitelist:",df["label"].isin(DTD_KEEP).sum(),"images")

    bad = df[~df["ok"]]

    if len(bad) > 0:
        warnings.append(f"DTD bad files: {len(bad)}")

    good = df[df["ok"]]
    small = good[good[["w", "h"]].min(axis=1) < MIN_BG_SIDE]

    if len(small) > 0:
        warnings.append(f"DTD smaller than {MIN_BG_SIDE}px: {len(small)} files")
    return df

# ============================================================
# 6. REAL TEST INSPECTION
# ============================================================

def inspect_real():
    """Checks real photos and creates real_test_manifest.csv."""

    root = ROOT / "data" / "real_test"

    if not root.exists():
        warnings.append(f"No folder {root}")
        return

    rows = []

    for class_dir in sorted(root.iterdir()):

        if not class_dir.is_dir():
            continue

        label = class_dir.name

        for img in class_dir.rglob("*"):

            if not img.is_file():
                continue

            if img.suffix.lower() not in IMG_EXT:
                continue

            rows.append(
                {
                    "path": str(img.relative_to(ROOT)).replace("\\", "/"),
                    "label": label,
                }
            )

    df = pd.DataFrame(rows)

    manifest = root / "real_test_manifest.csv"
    df.to_csv(manifest, index=False)

    print(f"\nReal images: {len(df)}")
    print(f"Real classes: {df['label'].nunique()}")
    print(f"Manifest saved: {manifest}")

    return df

# ============================================================
# 7. MAIN
# ============================================================

def main():

    df_pv = inspect_plantvillage()
    df_dtd = inspect_dtd()
    df_real = inspect_real()

    if df_pv is not None:
        df_pv.to_csv(INTERIM / "inspection_plantvillage.csv", index=False)
    if df_dtd is not None:
        df_dtd.to_csv(INTERIM / "inspection_dtd.csv", index=False)

    print("=" * 50)

    for warning in warnings:
        print("WARNING:", warning)
    if errors:
        raise SystemExit("CRITICAL PROBLEMS:\n" + "\n".join(errors))

    print(
        f"No critical problems. "
        f"Warnings: {len(warnings)}. "
        f"Files in {INTERIM}"
    )

if __name__ == "__main__":
    main()