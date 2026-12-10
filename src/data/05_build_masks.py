"""05_build_masks.py Builds leaf masks for PlantVillage images (used later by 06_compose_dtd)."""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os
import shutil

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

cv2.setNumThreads(1)

# ============================================================
# 2. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "data" / "prepared"
MASKS = PREPARED / "masks"
CLEANED_PV = ROOT / "data" / "cleaned" / "plantvillage"
REPORTS = ROOT / "reports" / "05_masks"

BORDER_FRACTION = 0.05     
KERNEL_SIZE = 5            
MIN_COMPONENT_RATIO = 0.15 
GRABCUT_ITERS = 4
SEED_ERODE = 3             
EDGE_ERODE_PX = 1

MIN_VALID_FRAC = 0.01      
MIN_LEAF_FRAC = 0.10       
MAX_LEAF_FRAC = 0.90       
MIN_SOLIDITY = 0.60              

WARN_BAD_SHARE = 15.0      
MAX_FAILED_SHARE = 0.5     

WORKERS = max(1, (os.cpu_count() or 2) - 1)
RANDOM_STATE = 42
PREVIEW_CLASSES = 6
DEBUG_LIMIT = None       

errors = []
warnings = []

# ============================================================
# 3. SEGMENTATION METHODS
# ============================================================

def otsu_mask(values):
    """Binarizes a float map with the Otsu threshold (high values = leaf)."""

    low, high = float(values.min()), float(values.max())
    if high - low < 1e-6:
        return np.zeros(values.shape, dtype=bool)

    scaled = ((values - low) / (high - low) * 255).astype(np.uint8)
    _, binary = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary > 0

def border_pixels(array):
    """Returns pixels of the border strip as an (N, C) array."""

    h, w = array.shape[:2]
    size = max(1, int(min(h, w) * BORDER_FRACTION))
    channels = array.shape[2] if array.ndim == 3 else 1

    return np.concatenate([
        array[:size].reshape(-1, channels),
        array[-size:].reshape(-1, channels),
        array[:, :size].reshape(-1, channels),
        array[:, -size:].reshape(-1, channels),
    ])

def mask_color(rgb):
    """Method A: distance from the background colour in Lab.

    Does not rely on the leaf being green, so it works for brown and yellow
    diseased leaves too."""

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    background = np.median(border_pixels(lab), axis=0)
    distance = np.linalg.norm(lab - background, axis=2)
    distance = cv2.GaussianBlur(distance, (5, 5), 0)
    return otsu_mask(distance)

def mask_saturation(rgb):
    """Method B: saturation. The PlantVillage background is gray, the leaf is not."""

    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1].astype(np.float32)
    saturation = cv2.GaussianBlur(saturation, (5, 5), 0)
    return otsu_mask(saturation)

def mask_texture(rgb):
    """Method C: local gradient energy. The background is smooth, the leaf has veins and spots."""

    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    energy = cv2.GaussianBlur(cv2.magnitude(gx, gy), (0, 0), 3)
    return otsu_mask(energy)

def mask_grabcut(rgb, seed_a, seed_b):
    """Method D: GrabCut started from the two colour-based masks.

    Where both masks agree on the leaf it is sure foreground, where both say
    background it is sure background, the rest is left for GrabCut to decide."""

    either = seed_a | seed_b
    both = seed_a & seed_b

    kernel = np.ones((3, 3), np.uint8)
    sure_fg = cv2.erode(both.astype(np.uint8), kernel, iterations=SEED_ERODE) > 0
    sure_bg = cv2.erode((~either).astype(np.uint8), kernel, iterations=SEED_ERODE) > 0

    if sure_fg.sum() < 50 or sure_bg.sum() < 50:
        return either

    state = np.full(either.shape, cv2.GC_PR_BGD, np.uint8)
    state[either] = cv2.GC_PR_FGD
    state[sure_bg] = cv2.GC_BGD
    state[sure_fg] = cv2.GC_FGD

    try:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.grabCut(bgr, state, None, np.zeros((1, 65)), np.zeros((1, 65)), GRABCUT_ITERS, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return either
    return (state == cv2.GC_FGD) | (state == cv2.GC_PR_FGD)

# ============================================================
# 4. MASK CLEANING AND QUALITY
# ============================================================

def clean_mask(mask):
    """Removes noise, keeps the main component(s) and fills holes inside the leaf."""

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (KERNEL_SIZE, KERNEL_SIZE))
    binary = mask.astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return np.zeros(mask.shape, dtype=bool)

    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, area in enumerate(areas) if area >= areas.max() * MIN_COMPONENT_RATIO]
    binary = np.isin(labels, keep).astype(np.uint8)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)

def iou(a, b):
    """Intersection over union of two boolean masks."""

    union = (a | b).sum()
    return 1.0 if union == 0 else float((a & b).sum() / union)

def mask_stats(mask):
    """Leaf share, solidity and the share of the image border covered by the mask."""

    area = int(mask.sum())
    leaf_frac = area / mask.size
    solidity = 0.0

    if area > 0:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull_area = cv2.contourArea(cv2.convexHull(np.vstack(contours)))
        solidity = min(1.0, area / hull_area) if hull_area > 0 else 0.0

    ring = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    return leaf_frac, solidity, float(ring.mean())

def leaf_contrast(rgb, mask):
    """Lab distance between the median colour of the leaf and of the rest of the image."""

    if mask.mean() < MIN_VALID_FRAC or mask.mean() > 1 - MIN_VALID_FRAC:
        return 0.0

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    return float(np.linalg.norm(np.median(lab[mask], axis=0) - np.median(lab[~mask], axis=0)))

def get_status(leaf_frac, solidity, contrast, crop):
    """ok - replace the background; no_background - nothing to replace; suspicious - keep the original."""

    if leaf_frac < MIN_LEAF_FRAC:
        return "suspicious"
    if crop != "Corn" and leaf_frac > MAX_LEAF_FRAC:
        return "no_background"
    if solidity < MIN_SOLIDITY:
        return "suspicious"
    return "ok"

def segment_leaf(rgb):
    """Runs all methods and chooses the candidate that agrees most with the others."""

    seed_color = clean_mask(mask_color(rgb))
    seed_saturation = clean_mask(mask_saturation(rgb))

    candidates = {
        "color": seed_color,
        "saturation": seed_saturation,
        "texture": clean_mask(mask_texture(rgb)),
        "grabcut": clean_mask(mask_grabcut(rgb, seed_color, seed_saturation)),
    }

    agreement = {}
    for name, mask in candidates.items():
        if mask.mean() < MIN_VALID_FRAC:
            agreement[name] = -1.0
            continue
        others = [iou(mask, other) for key, other in candidates.items() if key != name]
        agreement[name] = float(np.mean(others))

    best = max(agreement, key=agreement.get)
    return best, candidates[best], agreement[best]

# ============================================================
# 5. BUILDING MASKS
# ============================================================

def to_relative(path):
    """Stores paths relative to the project root, so the manifest is portable."""

    return Path(path).relative_to(ROOT).as_posix()

def mask_path_for(image_path):
    """data/cleaned_v/plantvillage/<class>/<name>.jpg -> data/prepared_v/masks/<class>/<name>.png"""

    relative = (ROOT / image_path).relative_to(CLEANED_PV)
    return MASKS / relative.with_suffix(".png")

def process_image(task):
    """Builds and saves the mask of one image. Runs in a worker process."""

    index, image_path, crop = task
    try:
        with Image.open(ROOT / image_path) as img:
            rgb = np.asarray(img.convert("RGB"))

        method, mask, agreement = segment_leaf(rgb)
        leaf_frac, solidity, border_touch = mask_stats(mask)
        contrast = leaf_contrast(rgb, mask)

        final = mask
        if EDGE_ERODE_PX > 0:
            size = 2 * EDGE_ERODE_PX + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            final = cv2.erode(mask.astype(np.uint8), kernel) > 0

        destination = mask_path_for(image_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(final.astype(np.uint8) * 255).save(destination)

        return {
            "index": index,
            "mask_path": to_relative(destination),
            "method": method,
            "leaf_frac": round(leaf_frac, 4),
            "solidity": round(solidity, 4),
            "border_touch": round(border_touch, 4),
            "agreement": round(agreement, 4),
            "contrast": round(contrast, 1),
            "status": get_status(leaf_frac, solidity, contrast, crop),
        }
    except Exception as error:
        return {"index": index, "status": "failed", "error": str(error)}

def build_masks(manifest):
    """Builds masks for all manifest images in parallel."""

    tasks = list(zip(range(len(manifest)), manifest["path"], manifest["crop"]))

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = list(tqdm(pool.map(process_image, tasks, chunksize=64), total=len(tasks), desc="Building masks"))

    result = pd.DataFrame(rows).set_index("index").sort_index()
    return manifest.join(result)

# ============================================================
# 6. REPORTS
# ============================================================

def summarize(df):
    """Status shares, leaf share and chosen methods per class."""

    status = pd.crosstab(df["label"], df["status"], normalize="index") * 100
    for name in ("ok", "no_background", "suspicious", "failed"):
        if name not in status.columns:
            status[name] = 0.0

    summary = status[["ok", "no_background", "suspicious", "failed"]].round(1)
    summary.insert(0, "images", df.groupby("label").size())
    summary["mean_leaf_frac"] = df.groupby("label")["leaf_frac"].mean().round(2)

    methods = pd.crosstab(df["label"], df["method"], normalize="index") * 100
    summary = summary.join(methods.round(1).add_prefix("m_"))
    summary = summary.sort_values("suspicious", ascending=False)
    summary.to_csv(REPORTS / "masks_summary.csv")

    print("\nMask status by class, % (sorted by suspicious):")
    print(summary.to_string())

    total = df["status"].value_counts(normalize=True).mul(100).round(1)
    print("\nTotal:")
    print(total.to_string())

    failed_share = float((df["status"] == "failed").mean() * 100)
    if failed_share > MAX_FAILED_SHARE:
        errors.append(f"Failed images: {failed_share:.1f}% (limit {MAX_FAILED_SHARE}%)")

    bad_share = summary["suspicious"] + summary["failed"]
    for label, share in bad_share[bad_share > WARN_BAD_SHARE].items():
        warnings.append(f"{label}: {share:.1f}% suspicious/failed masks")

    return summary

def draw_outline(rgb, mask):
    """Draws the mask contour over the image."""

    out = rgb.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (255, 0, 0), 1)
    return out

def save_preview(df, summary, filename="masks_preview.png", columns=6):
    """Shows 3 random and 3 least agreed masks for the classes with the most problems."""

    worst = (summary["suspicious"] + summary["failed"]).sort_values(ascending=False).head(PREVIEW_CLASSES).index
    fig, axes = plt.subplots(len(worst), columns, figsize=(2 * columns, len(worst) * 2.2), squeeze=False)

    for row, label in enumerate(worst):
        part = df[(df["label"] == label) & df["mask_path"].notna()]
        random_part = part.sample(n=min(columns // 2, len(part)), random_state=RANDOM_STATE)
        low_part = part.drop(random_part.index).nsmallest(columns // 2, "agreement")
        selected = pd.concat([random_part, low_part])

        for col in range(columns):
            ax = axes[row, col]
            ax.axis("off")
            if col >= len(selected):
                continue

            item = selected.iloc[col]
            
            with Image.open(ROOT / item["path"]) as img:
                rgb = np.asarray(img.convert("RGB"))
            mask = np.asarray(Image.open(ROOT / item["mask_path"])) > 0

            ax.imshow(draw_outline(rgb, mask))
            ax.set_title(f"{item['method']} {item['leaf_frac']:.2f} {item['status']}", fontsize=6)
            if col == 0:
                ax.text(0, -0.25, label, transform=ax.transAxes, fontsize=8)

    plt.tight_layout()
    plt.savefig(REPORTS / filename, dpi=150)
    plt.close()

# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("Loading manifest...")
    path = PREPARED / "pv_manifest.csv"
    if not path.exists():
        raise SystemExit(f"No {path}. Run 04_preparation.py first.")

    manifest = pd.read_csv(path)
    if DEBUG_LIMIT:
        manifest = manifest.sample(n=min(DEBUG_LIMIT, len(manifest)), random_state=RANDOM_STATE).reset_index(drop=True)
        warnings.append(f"DEBUG_LIMIT={DEBUG_LIMIT}: only a part of the images is processed")

    print(f"PlantVillage images: {len(manifest)}, workers: {WORKERS}")

    if MASKS.exists():
        shutil.rmtree(MASKS)
    MASKS.mkdir(parents=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("\n1. Building masks")
    df = build_masks(manifest)

    print("\n2. Mask summary")
    summary = summarize(df)

    print("\n3. Preview")
    save_preview(df, summary)

    missing = df["mask_path"].notna() & ~df["mask_path"].map(lambda p: isinstance(p, str) and (ROOT / p).exists())
    if missing.any():
        errors.append(f"Mask files are missing on disk: {int(missing.sum())}")

    df["replace_bg"] = df["status"] == "ok"
    df.to_csv(PREPARED / "pv_masks_manifest.csv", index=False)

    print("=" * 50)

    for warning in warnings:
        print("WARNING:", warning)
    if errors:
        raise SystemExit("CRITICAL PROBLEMS:\n" + "\n".join(errors))

    print(
        f"Masks completed. Warnings: {len(warnings)}. "
        f"Masks in {MASKS}, manifest {PREPARED / 'pv_masks_manifest.csv'}"
    )

if __name__ == "__main__":
    main()