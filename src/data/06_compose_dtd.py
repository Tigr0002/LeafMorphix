"""06_compose_dtd.py Replaces the background of selected PlantVillage leaves with DTD textures."""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
import shutil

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
PREPARED = ROOT / "data" / "prepared"
COMPOSED = PREPARED / "composed"
REPORTS = ROOT / "reports" / "06_compose"

REPLACE_SHARE = 1.0        
EDGE_BLUR = 5              
JPEG_QUALITY = 95
RANDOM_STATE = 42

CATEGORY_WEIGHT = {
    "bumpy": 3, "cracked": 3, "fibrous": 3, "grooved": 3, "pitted": 3,
    "porous": 3, "stratified": 3, "matted": 3, "wrinkled": 3,
    "blotchy": 2, "stained": 2, "marbled": 2, "flecked": 2, "freckled": 2,
    "woven": 1, "knitted": 1, "lined": 1, "scaly": 1,
}

PREVIEW_PAIRS = 8
CORN_BORDER_PX = 6
CORN_LEAF_FRAC_TRIGGER = 0.95

errors = []
warnings = []

# ============================================================
# 3. COMMON FUNCTIONS
# ============================================================

def to_relative(path):
    """Stores paths relative to the project root, so the manifest is portable."""

    return Path(path).relative_to(ROOT).as_posix()

def load_rgb(path):
    """Loads an image from a project-relative path as an RGB array."""

    with Image.open(ROOT / path) as img:
        return np.asarray(img.convert("RGB"))

def choose_images(df):
    """Chooses the same share of images in every class.

    Only images with replace_bg=True can be chosen, so classes with many
    'no_background' / 'suspicious' masks (Corn) get a smaller share."""

    rng = np.random.default_rng(RANDOM_STATE)
    chosen = []

    for label, part in df.groupby("label"):
        eligible = part[part["replace_bg"]].index.to_numpy()
        n = min(int(round(len(part) * REPLACE_SHARE)), len(eligible))
        chosen.extend(rng.choice(eligible, size=n, replace=False))
    return set(chosen)

# ============================================================
# 4. BACKGROUNDS
# ============================================================

def load_backgrounds():
    """Loads the DTD manifest and prepares a separate pool for every split."""

    df = pd.read_csv(PREPARED / "dtd_manifest.csv")
    df["weight"] = df["label"].map(CATEGORY_WEIGHT)
    unknown = df[df["weight"].isna()]["label"].unique()

    if len(unknown) > 0:
        errors.append(f"DTD: no weight for categories {sorted(unknown)}")
    df["weight"] = df["weight"].fillna(1)

    pools = {}
    for split, part in df.groupby("split"):
        part = part.reset_index(drop=True)
        pools[split] = {"table": part, "uses": np.zeros(len(part))}
    return pools

def pick_background(pool, rng):
    """Chooses a background: rare categories and already used images are less likely."""

    weights = pool["table"]["weight"].to_numpy() / (1 + pool["uses"])
    i = rng.choice(len(weights), p=weights / weights.sum())
    pool["uses"][i] += 1
    return pool["table"].iloc[i]

def prepare_background(rgb, size, rng):
    """Scales the texture up if needed, then takes a random crop and a random flip."""

    h, w = rgb.shape[:2]
    target_h, target_w = size
    scale = max(target_h / h, target_w / w, 1.0)
    if scale > 1.0:
        rgb = cv2.resize(rgb, (int(np.ceil(w * scale)), int(np.ceil(h * scale))), interpolation=cv2.INTER_CUBIC)

    h, w = rgb.shape[:2]
    top = rng.integers(0, h - target_h + 1)
    left = rng.integers(0, w - target_w + 1)
    crop = rgb[top:top + target_h, left:left + target_w]

    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    return np.ascontiguousarray(crop)

def open_corn_borders(mask, crop):
    """For corn images where the leaf occupies almost the whole frame,
    removes a thin border of the mask so background replacement
    becomes visible."""

    if crop != "Corn":
        return mask
    
    if mask.mean() < CORN_LEAF_FRAC_TRIGGER:
        return mask
    
    touches_border = (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
    if not touches_border:
        return mask

    result = mask.copy()
    result[:CORN_BORDER_PX, :] = False
    result[-CORN_BORDER_PX:, :] = False
    result[:, :CORN_BORDER_PX] = False
    result[:, -CORN_BORDER_PX:] = False
    return result

# ============================================================
# 5. COMPOSING
# ============================================================

def compose(leaf, mask, background):
    """Puts the leaf on the background with a soft (blurred) mask edge."""

    alpha = cv2.GaussianBlur(mask.astype(np.float32), (EDGE_BLUR, EDGE_BLUR), 0)[:, :, None]
    result = leaf * alpha + background * (1 - alpha)
    return np.clip(result, 0, 255).astype(np.uint8)

def compose_all(df, chosen, pools):
    """Composes the chosen images and returns the final manifest."""

    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    failed = 0

    for index, row in tqdm(df.iterrows(), total=len(df), desc="Composing"):
        final = {
            "path": row["path"], "label": row["label"], "class_idx": row["class_idx"],
            "crop": row["crop"], "group": row["group"], "split": row["split"],
            "bg_replaced": False, "bg_path": None, "bg_label": None,
        }

        if index in chosen:
            try:
                leaf = load_rgb(row["path"])
                mask = load_rgb(row["mask_path"])[:, :, 0] > 0
                mask = open_corn_borders(mask, row["crop"])

                background = pick_background(pools[row["split"]], rng)
                texture = prepare_background(load_rgb(background["path"]), leaf.shape[:2], rng)

                image = compose(leaf.astype(np.float32), mask, texture.astype(np.float32))

                destination = COMPOSED / row["label"] / (Path(row["path"]).stem + ".jpg")
                destination.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image).save(destination, quality=JPEG_QUALITY)

                final["path"] = to_relative(destination)
                final["bg_replaced"] = True
                final["bg_path"] = background["path"]
                final["bg_label"] = background["label"]
            except Exception as error:
                failed += 1
                if failed <= 3:
                    print(f"WARNING: cannot compose {row['path']}: {error}")

        final["original_path"] = row["path"]
        rows.append(final)

    if failed > 0:
        warnings.append(f"Composing failed for {failed} images, originals are kept")
    return pd.DataFrame(rows)

# ============================================================
# 6. REPORTS
# ============================================================

def summarize(manifest):
    """Share of replaced backgrounds per class and per split."""

    table = manifest.groupby("label").agg(
        images=("path", "count"),
        replaced=("bg_replaced", "sum"),
    )
    table["replaced_%"] = (table["replaced"] / table["images"] * 100).round(1)
    table.to_csv(REPORTS / "compose_summary.csv")

    print("\nReplaced backgrounds by class:")
    print(table.sort_values("replaced_%").to_string())

    by_split = manifest.groupby("split")["bg_replaced"].mean().mul(100).round(1)
    print("\nReplaced share by split, %:")
    print(by_split.to_string())

    low = table[table["replaced_%"] < REPLACE_SHARE * 100 * 0.5]
    for label, row in low.iterrows():
        warnings.append(f"{label}: only {row['replaced_%']}% backgrounds replaced")

    used = manifest["bg_label"].value_counts()
    print("\nDTD categories used:")
    print(used.to_string())

def save_preview(manifest, filename="compose_preview.png"):
    """Original (top) and composed (bottom) images: check the leaf edge by eye."""

    replaced = manifest[manifest["bg_replaced"]]
    selected = replaced.sample(n=min(PREVIEW_PAIRS, len(replaced)), random_state=RANDOM_STATE)

    fig, axes = plt.subplots(2, PREVIEW_PAIRS, figsize=(2 * PREVIEW_PAIRS, 4.4), squeeze=False)
    for col in range(PREVIEW_PAIRS):
        axes[0, col].axis("off")
        axes[1, col].axis("off")
        if col >= len(selected):
            continue

        item = selected.iloc[col]
        axes[0, col].imshow(load_rgb(item["original_path"]))
        axes[1, col].imshow(load_rgb(item["path"]))
        axes[1, col].set_title(item["label"], fontsize=6)

    plt.tight_layout()
    plt.savefig(REPORTS / filename, dpi=150)
    plt.close()

# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("Loading manifests...")
    path = PREPARED / "pv_masks_manifest.csv"
    if not path.exists():
        raise SystemExit(f"No {path}. Run 05_build_masks.py first.")

    df = pd.read_csv(path)
    df["replace_bg"] = df["replace_bg"].astype(bool)
    pools = load_backgrounds()

    for split in df["split"].unique():
        if split not in pools:
            errors.append(f"No DTD backgrounds for split {split}")
    if errors:
        raise SystemExit("CRITICAL PROBLEMS:\n" + "\n".join(errors))

    if COMPOSED.exists():
        shutil.rmtree(COMPOSED)
    COMPOSED.mkdir(parents=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print(f"PlantVillage images: {len(df)}, can be replaced: {int(df['replace_bg'].sum())}")

    print("\n1. Choosing images")
    chosen = choose_images(df)
    print(f"Chosen: {len(chosen)}")

    print("\n2. Composing")
    manifest = compose_all(df, chosen, pools)

    print("\n3. Summary")
    summarize(manifest)

    print("\n4. Preview")
    save_preview(manifest)

    missing = manifest["path"].map(lambda p: not (ROOT / p).exists())
    if missing.any():
        errors.append(f"Image files are missing on disk: {int(missing.sum())}")
        
    manifest.to_csv(PREPARED / "pv_final_manifest.csv", index=False)

    print("=" * 50)

    for warning in warnings:
        print("WARNING:", warning)
    if errors:
        raise SystemExit("CRITICAL PROBLEMS:\n" + "\n".join(errors))

    print(
        f"Composing completed. Warnings: {len(warnings)}. "
        f"Images in {COMPOSED}, manifest {PREPARED / 'pv_final_manifest.csv'}"
    )

if __name__ == "__main__":
    main()