"""predict.py Loads the final model and answers for one photo: class, confidence, "not sure" or "blurry"."""

# ============================================================
# 1. IMPORTS
# ============================================================

from functools import lru_cache
from pathlib import Path
import json
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

# ============================================================
# 2. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = None
THRESHOLD_FILE = ROOT / "reports" / "12_final_eval" / "real" / "threshold.json"

DEFAULT_ARCH = "mobilenet_v3_large"
DEFAULT_IMAGE_SIZE = 224
DEFAULT_RESIZE = 256

BLUR_MIN = 90.0
BLUR_SIDE = 256

TOP_K = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MESSAGES = {
    "ok": "Most likely: {disease} ({crop}).",
    "not_sure": "Not sure. Please take a closer photo of one leaf, in the center of the frame, in daylight.",
    "blurry": "The photo is too blurry. Please take another one and hold the camera steady.",
}

# ============================================================
# 3. LOADING
# ============================================================

def find_model():
    """Returns the path of the final model checkpoint."""

    if MODEL_PATH is not None:
        return Path(MODEL_PATH)

    found = sorted((ROOT / "models").glob("*/real/final.pt"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise FileNotFoundError(f"No final.pt in {ROOT / 'models'}/*/real/. Set MODEL_PATH in predict.py.")
    return found[-1]

def build_model(arch, num_classes):
    """The same model as in training: a new last layer, no ImageNet weights (they are inside the checkpoint)."""

    model = models.get_model(arch, weights=None)

    if arch.startswith("mobilenet_v3"):
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif arch.startswith("efficientnet"):
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    return model

@lru_cache(maxsize=1)
def load_model():
    """Loads the model, the class list and the threshold once. Returns (model, classes, transform, threshold)."""

    path = find_model()
    print(f"Model: {path}")

    checkpoint = torch.load(path, map_location=DEVICE)
    classes = checkpoint["classes"]

    model = build_model(checkpoint.get("arch", DEFAULT_ARCH), len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE).eval()

    transform = transforms.Compose([
        transforms.Resize(checkpoint.get("resize", DEFAULT_RESIZE)),
        transforms.CenterCrop(checkpoint.get("image_size", DEFAULT_IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    if not THRESHOLD_FILE.exists():
        raise FileNotFoundError(f"No {THRESHOLD_FILE}. Run 12_final_eval.py first.")
    with open(THRESHOLD_FILE, encoding="utf-8") as f:
        threshold = float(json.load(f)["threshold"])

    return model, classes, transform, threshold

# ============================================================
# 4. PHOTO CHECKS
# ============================================================

def open_image(image):
    """Accepts a path or a PIL image and returns an RGB image with the phone rotation applied."""

    if not isinstance(image, Image.Image):
        image = Image.open(image)
    return ImageOps.exif_transpose(image).convert("RGB")

def blur_score(image):
    """Variance of the Laplacian: the lower, the blurrier the photo."""

    gray = np.asarray(image.convert("L"))
    height, width = gray.shape
    scale = BLUR_SIDE / min(height, width)
    gray = cv2.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def split_name(label):
    """'Tomato___Late_blight' -> ('Tomato', 'Late blight')."""

    crop, _, disease = label.partition("___")
    return crop.replace("_", " ").strip(), disease.replace("_", " ").strip()

# ============================================================
# 5. PREDICTION
# ============================================================

@torch.inference_mode()
def predict(image):
    """Answers for one photo (a path or a PIL image).

    status: 'ok' (the answer is shown), 'not_sure' (confidence below the threshold)
    or 'blurry' (the model is not run). 'top' holds the closest classes for every
    status except 'blurry'; the app should not show them as an answer when status is 'not_sure'."""

    model, classes, transform, threshold = load_model()
    image = open_image(image)

    score = blur_score(image)
    result = {
        "status": "blurry", "message": MESSAGES["blurry"], "label": None, "crop": None, "disease": None,
        "confidence": None, "top": [], "blur_score": round(score, 1), "threshold": threshold,
    }
    if score < BLUR_MIN:
        return result

    probs = model(transform(image).unsqueeze(0).to(DEVICE)).softmax(dim=1)[0].cpu()
    values, indices = probs.topk(min(TOP_K, len(classes)))
    top = [{"label": classes[i], "probability": round(float(v), 4)} for v, i in zip(values, indices)]

    confidence = top[0]["probability"]
    result["top"] = top
    result["confidence"] = confidence

    if confidence < threshold:
        result["status"] = "not_sure"
        result["message"] = MESSAGES["not_sure"]
        return result

    crop, disease = split_name(top[0]["label"])
    result.update(status="ok", label=top[0]["label"], crop=crop, disease=disease)
    result["message"] = MESSAGES["ok"].format(crop=crop, disease=disease)
    return result

# ============================================================
# 6. COMMAND LINE: python predict.py <photo or folder>
# ============================================================

def main():

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python predict.py <photo or folder>")

    target = Path(sys.argv[1])
    if target.is_dir():
        files = sorted(p for p in target.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    else:
        files = [target]

    for path in files:
        result = predict(path)
        confidence = "-" if result["confidence"] is None else f"{result['confidence']:.2f}"
        print(f"{path.name[:40]:40} {result['status']:9} conf {confidence:>5}  blur {result['blur_score']:7.1f}  {result['label'] or ''}")

if __name__ == "__main__":
    main()