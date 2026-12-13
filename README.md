# LeafMorphix

Plant leaf disease classifier. Upload a photo of one leaf (apple, corn, potato, tomato or grape) and the model shows the most likely disease. If the photo is blurry or the model is not confident, it asks for a better photo instead of giving an unreliable answer.

The model is a MobileNetV3-Large fine-tuned from ImageNet weights, wrapped in a small Gradio web app.

## Quick start (run the demo)

Tested with **Python 3.14.3** on Windows. Python 3.10 or newer is required.

### 1. Get the code and install dependencies

```bash
git clone https://github.com/Tigr0002/LeafMorphix.git
cd LeafMorphix

python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install the libraries:

```bash
pip install -r requirements.txt
```

If PowerShell refuses to activate the environment ("running scripts is disabled"), run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 2. Download the model weights

The weights are not stored in the repository (the `models/` folder is git-ignored). Download `final.pt` from the [Releases page](https://github.com/Tigr0002/LeafMorphix/releases/tag/v1.0) and put it exactly here:

```
models/11_final_train/real/final.pt
```

Or do it from the terminal (run from the project root):

```powershell
# Windows PowerShell
# Windows PowerShell (curl.exe ships with Windows 10/11; keep the ".exe")
New-Item -ItemType Directory -Force models/11_final_train/real
curl.exe -L https://github.com/Tigr0002/LeafMorphix/releases/download/v1.0/final.pt -o models/11_final_train/real/final.pt
```

```bash
# macOS / Linux
mkdir -p models/11_final_train/real
curl -L https://github.com/Tigr0002/LeafMorphix/releases/download/v1.0/final.pt -o models/11_final_train/real/final.pt
```

The "not sure" threshold is already in the repository (`reports/12_final_eval/real/threshold.json`), nothing to download for it.

### 3. Start the app

From the project root:

```bash
python src/app/app.py
```

Open http://127.0.0.1:7860 in your browser, upload a leaf photo and press **Analyze**. Stop the app with `Ctrl+C`.

You can also test a single photo (or a whole folder) without the web page:

```bash
python src/app/predict.py path/to/photo.jpg
```

### What the answers mean

| Status | Meaning |
|---|---|
| ✅ ok | The model is confident: it shows the crop, the disease and the top-3 classes. |
| ❓ not sure | Confidence is below the threshold chosen on the validation set. No diagnosis is shown, the app asks for a closer photo of one leaf in daylight. |
| ⚠️ blurry | The photo failed the blur check (variance of the Laplacian), the model is not run. |

Tips for a good test photo: one leaf, in the center of the frame, in daylight, in focus.

## Results

All four setups use the same MobileNetV3-Large, epochs and learning rate. They differ only in
whether real photos are mixed into training (20% of every epoch) and in augmentation (basic or
strong). Metric: macro-F1 on the validation split, last epoch. Baseline = PlantVillage images
with DTD backgrounds, basic augmentation, no real photos. Final = real photos plus strong
augmentation. The final setup was chosen on this validation split, so its numbers are slightly
optimistic. Each setup was trained once (one seed).

| Setup | Real photos (val) | PlantVillage with DTD backgrounds (val) |
|---|---|---|
| Baseline: PlantVillage only, basic augmentation | 0.157 | 0.983 |
| PlantVillage only, strong augmentation | 0.280 | 0.969 |
| With real photos, basic augmentation | 0.731 | 0.979 |
| **Final: with real photos, strong augmentation** | **0.754** | 0.961 |

Full tables and plots are in `reports/10_experiments/real/`.

For what I chose and why, what worked, what did not and what I would do differently, see [WRITEUP.md](WRITEUP.md).

## How the model was built

The scripts in `src/` are included so the work can be read and reviewed. They are numbered in the order they were run:

| Script | What it does |
|---|---|
| `01_inspection.py` | Checks that the raw images open and have the expected size and classes |
| `02_eda.py` | Class balance, near-duplicate detection (perceptual hash), background check |
| `03_cleaning.py` | Keeps the five selected crops and the chosen DTD textures |
| `04_preparation.py` | Leak-free train/val/test split (near-duplicates stay in one split) |
| `05_build_masks.py` | Builds leaf masks with four segmentation methods and picks the best |
| `06_compose_dtd.py` | Replaces the plain PlantVillage background with DTD textures |
| `07_prepare_real.py` | Adds real photos to the manifest, with their own splits |
| `08_baseline.py` | Baseline model |
| `09_error_analysis.py` | Error analysis of the baseline: confusion matrix, weakest classes, confidence of wrong answers |
| `10_experiments.py` | Compares real photos in train and augmentation strength |
| `11_final_train.py` | Trains the final model |
| `12_final_eval.py` | Picks the "not sure" threshold, one run on the test split |
| `predict.py`, `app.py` | Inference and the Gradio demo |

## Limitations

- **The full pipeline is not reproducible from this repository.** The real leaf photos used in `07`-`12` were collected by hand (plus a few images from various public sources that were not tracked), so they are not published. Only the demo is expected to run end to end. PlantVillage and DTD are public, but they are not included here (the `data/` folder is git-ignored).
- PlantVillage photos are taken in a lab on plain backgrounds, which is why real photos and DTD backgrounds were added to the training. The model is still more reliable on clean photos than on cluttered field photos.
- Only five crops and their listed diseases are supported. A leaf of any other plant will get a wrong answer or "not sure".
- The result is a decision aid, not a substitute for an agronomist.
