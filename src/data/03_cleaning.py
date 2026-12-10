"""03_cleaning.py Filters and saves cleaned PlantVillage and DTD datasets."""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
import shutil

import pandas as pd
from tqdm import tqdm

# ============================================================
# 2. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CLEANED = ROOT / "data" / "cleaned"
INTERIM = ROOT / "data" / "interim"
REPORTS = ROOT / "reports" / "03_cleaning"

PV_ROOT = RAW / "plantvillage"
DTD_ROOT = RAW / "dtd"

PV_CROPS = ("Apple", "Corn", "Potato", "Tomato", "Grape")
PV_CLASSES = {
    "Apple": 4,
    "Corn": 4,
    "Potato": 3,
    "Tomato": 10,
    "Grape": 4,
}

DTD_KEEP = (
    "bumpy", "blotchy", "cracked", "fibrous",
    "flecked", "freckled", "grooved", "marbled",
    "matted", "pitted", "porous", "stained",
    "stratified", "wrinkled", "woven", "knitted",
    "lined", "scaly",
)

INTERIM.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

# ============================================================
# 3. COMMON FUNCTIONS
# ============================================================

def load_inspection(filename):
    """Loads an inspection report and returns valid image records."""

    df = pd.read_csv(INTERIM / filename)
    valid = df["ok"].astype(str).str.lower().isin(("true", "1", "yes"))
    return df[valid].dropna(subset=["path", "label"]).copy()

def reset_directory(path):
    """Removes an existing output directory and creates a new one."""

    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)

def save_cleaned_dataset(df, source_root, target_root, dataset):
    """Copies selected images and returns their cleaned paths."""

    cleaned_paths = []

    for path in tqdm(df["path"], desc=f"Copying {dataset}"):
        source = Path(path)
        relative = source.relative_to(source_root)
        destination = target_root / relative

        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        cleaned_paths.append(str(destination))

    result = df.copy()
    result["cleaned_path"] = cleaned_paths
    return result

# ============================================================
# 4. PLANTVILLAGE CLEANING
# ============================================================

def clean_plantvillage():
    """Filters selected PlantVillage crops and saves their images."""

    df = load_inspection("inspection_plantvillage.csv")
    df = df[df["label"].str.startswith(PV_CROPS)].copy()

    if df.empty:
        raise SystemExit("No PlantVillage images after filtering.")
    classes = sorted(df["label"].unique())

    print(f"\nPlantVillage classes: {len(classes)}")

    for crop, expected in PV_CLASSES.items():
        found = [c for c in classes if c.startswith(crop)]
        if len(found) != expected:
            raise SystemExit(f"{crop}: found {len(found)} classes, expected {expected}")
    counts = df.groupby("label").size().sort_values()

    print("\nClass balance after filtering:")
    print(counts.to_string())

    target = CLEANED / "plantvillage"
    reset_directory(target)

    result = save_cleaned_dataset(df, PV_ROOT, target, "PlantVillage")
    result.to_csv(INTERIM / "cleaning_plantvillage.csv", index=False)
    return df, result

# ============================================================
# 5. DTD CLEANING
# ============================================================

def clean_dtd():
    """Filters selected DTD categories and saves their images."""

    df = load_inspection("inspection_dtd.csv")
    df = df[df["label"].isin(DTD_KEEP)].copy()

    if df.empty:
        raise SystemExit("No DTD images after filtering.")
    categories = set(df["label"].unique())
    missing = set(DTD_KEEP) - categories

    if missing:
        raise SystemExit(f"Missing DTD categories: {sorted(missing)}")
    counts = df.groupby("label").size().sort_values()

    print(f"\nDTD categories: {len(categories)}")
    print("\nImages per category:")
    print(counts.to_string())

    target = CLEANED / "dtd"
    reset_directory(target)
    result = save_cleaned_dataset(df, DTD_ROOT, target, "DTD")

    result.to_csv(INTERIM / "cleaning_dtd.csv", index=False)
    return df, result

# ============================================================
# 6. CLEANING SUMMARY
# ============================================================

def save_summary(pv_before, pv_after, dtd_before, dtd_after):
    """Saves the number of images before and after filtering."""

    summary = pd.DataFrame([
        {
            "dataset": "PlantVillage",
            "images_before": len(pv_before),
            "images_after": len(pv_after),
            "images_excluded": len(pv_before) - len(pv_after),
        },
        {
            "dataset": "DTD",
            "images_before": len(dtd_before),
            "images_after": len(dtd_after),
            "images_excluded": len(dtd_before) - len(dtd_after),
        },
    ])
    summary.to_csv(REPORTS / "cleaning_summary.csv", index=False)

    print("\nCleaning summary:")
    print(summary.to_string(index=False))

# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("Loading inspection reports...")

    pv_before = load_inspection("inspection_plantvillage.csv")
    dtd_before = load_inspection("inspection_dtd.csv")

    print(f"\nPlantVillage before cleaning: {len(pv_before)}")
    print(f"DTD before cleaning: {len(dtd_before)}")

    print("\n1. PlantVillage cleaning")
    pv_filtered, pv_after = clean_plantvillage()

    print("\n2. DTD cleaning")
    dtd_filtered, dtd_after = clean_dtd()

    print("\n3. Cleaning summary")
    save_summary(
        pv_before,
        pv_filtered,
        dtd_before,
        dtd_filtered
    )

    print("=" * 50)
    print("Cleaning completed successfully.")
    print(f"Cleaned datasets: {CLEANED}")
    print(f"Reports: {REPORTS}")
    print(f"Interim files: {INTERIM}")


if __name__ == "__main__":
    main()