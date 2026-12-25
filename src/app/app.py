"""app.py Gradio demo: upload a leaf photo, get the disease and what to do about it."""

# ============================================================
# 1. IMPORTS
# ============================================================

from html import escape

import gradio as gr

from predict import load_model, predict, split_name

# ============================================================
# 2. SETTINGS
# ============================================================

TITLE = "LeafMorphix"
DESCRIPTION = "Check an apple, corn, potato, tomato or grape leaf for disease."

SERVER_NAME = "127.0.0.1"
SERVER_PORT = 7860
SHARE = False

# ============================================================
# 3. RECOMMENDATIONS (general advice, no product names or doses)
# ============================================================

# (crop, word found in the class name) -> list of actions
ADVICE = {
    ("apple", "scab"): ["Rake and destroy fallen leaves.", "Prune the crown so leaves dry faster.", "Ask a specialist about a spring fungicide schedule."],
    ("apple", "black rot"): ["Remove mummified fruit and dead wood.", "Cut out cankers and disinfect tools.", "Protect the bark from injuries."],
    ("apple", "rust"): ["Remove nearby junipers or their galls if possible.", "Plant resistant varieties.", "Ask about preventive fungicides for early spring."],
    ("corn", "gray leaf spot"): ["Rotate with a non-corn crop.", "Manage crop residue after harvest.", "Choose resistant hybrids."],
    ("corn", "rust"): ["Scout the field often.", "Choose resistant hybrids.", "If it spreads early, ask an agronomist about fungicides."],
    ("corn", "northern"): ["Rotate crops.", "Manage infected residue.", "Choose resistant hybrids."],
    ("grape", "black rot"): ["Remove mummified berries and infected shoots.", "Open the canopy for airflow.", "Ask about protective sprays from early growth."],
    ("grape", "esca"): ["Mark affected vines and remove dead wood.", "Prune in dry weather and protect large cuts.", "Consult a specialist: there is no simple cure."],
    ("grape", "leaf blight"): ["Collect and destroy fallen leaves.", "Improve airflow in the canopy.", "Avoid wetting the leaves."],
    ("potato", "early blight"): ["Remove badly affected leaves.", "Keep plants well fed and watered at the soil.", "Rotate crops for 2–3 years."],
    ("potato", "late blight"): ["Act quickly: this disease spreads fast.", "Destroy infected plants; do not compost them.", "Contact an agronomist about urgent protection."],
    ("tomato", "bacterial"): ["Remove infected leaves.", "Do not handle wet plants.", "Use healthy seed and disinfect tools."],
    ("tomato", "target"): ["The model cannot tell these two diseases apart.", "Remove affected lower leaves and water at the soil.", "Mulch, rotate crops and confirm with a specialist."],
    ("tomato", "late blight"): ["Act quickly: this disease spreads fast.", "Destroy infected plants; do not compost them.", "Contact an agronomist about urgent protection."],
    ("tomato", "mold"): ["Lower humidity and ventilate the greenhouse.", "Space plants well.", "Remove infected leaves."],
    ("tomato", "septoria"): ["Remove affected lower leaves.", "Mulch and water at the soil.", "Clear plant debris and rotate crops."],
    ("tomato", "spider"): ["Check the undersides of leaves.", "Rinse plants with water and isolate the worst ones.", "Ask about predatory mites or a suitable miticide."],
    ("tomato", "curl"): ["Remove infected plants.", "Control whiteflies, which carry the virus.", "Use insect netting and resistant varieties."],
    ("tomato", "mosaic"): ["Remove infected plants; there is no cure.", "Wash hands and disinfect tools.", "Do not save seed from sick plants."],
}

HEALTHY_ADVICE = ["Keep checking the leaves regularly.", "Water at the soil, not over the leaves.", "Remove fallen leaves and weeds."]

PHOTO_TIPS = ["Photograph one leaf, in the center of the frame.", "Use daylight and a plain background.", "Hold the camera steady."]

# ============================================================
# 4. ANSWER FORMATTING
# ============================================================

def find_advice(label, crop):
    """Finds advice by crop and a keyword, so small differences in class names do not matter."""

    name = label.lower().replace("_", " ")
    for (advice_crop, keyword), actions in ADVICE.items():
        if crop.lower().startswith(advice_crop) and keyword in name.split("   ")[-1]:
            return actions
    return ["Isolate the plant and show the leaf to an agronomist."]

def card(kind, title, subtitle, heading, actions, note=""):
    """Builds the large colored result card."""

    items = "".join(f"<li>{escape(a)}</li>" for a in actions)
    foot = f"<p class='note'>{escape(note)}</p>" if note else ""
    return (
        f"<div class='card {kind}'><div class='verdict'><h2>{escape(title)}</h2>"
        f"<p>{escape(subtitle)}</p></div>"
        f"<div class='advice'><h3>{escape(heading)}</h3><ul>{items}</ul>{foot}</div></div>"
    )

def format_result(result):
    """Turns the predict() result into a card."""

    if result["status"] == "blurry":
        return card("blurry", "The photo is too blurry", "Please upload another one.", "How to take a better photo", PHOTO_TIPS)
    if result["status"] == "not_sure":
        return card("unsure", "Not sure", "Please upload a different photo.", "How to take a better photo", PHOTO_TIPS)

    label = result["label"]
    crop, disease = split_name(label)
    crop = crop.split(" (")[0]

    if disease.lower() == "healthy":
        return card("healthy", "Looks healthy", f"{crop} leaf", "Keep it that way", HEALTHY_ADVICE)

    if "target" in disease.lower():
        disease = "Early blight or Target spot"
    elif "gray leaf spot" in disease.lower():
        disease = "Cercospora (Gray) leaf spot"
    disease = disease.strip()

    return card(
        "disease", disease, f"Most likely, on this {crop.lower()} leaf", "What to do",
        find_advice(label, crop),
        "General advice only. Confirm the diagnosis with an agronomist before treating.",
    )

# ============================================================
# 5. APP LOGIC
# ============================================================

def placeholder():
    return card("empty", "Your result will appear here", "Upload a leaf photo and press Analyze.", "For a good photo", PHOTO_TIPS)

def analyze(image):
    """Runs predict() for one uploaded photo and returns the result card."""

    if image is None:
        return placeholder()

    try:
        return format_result(predict(image))
    except Exception as error:
        print(f"Prediction failed: {error}")
        return card("blurry", "Something went wrong", "The photo could not be analyzed.", "Try this", ["Upload a JPG or PNG photo and try again."])

# ============================================================
# 6. INTERFACE
# ============================================================

CSS = """
.gradio-container { background: linear-gradient(160deg, #e3f0df 0%, #c5ddc4 55%, #e9e4c9 100%) !important; min-height: 100vh; }
.dark .gradio-container { background: linear-gradient(160deg, #10231a 0%, #1b3526 60%, #27301c 100%) !important; }
#header { text-align: center; }
#header h1 { font-size: 2.6rem; margin-bottom: 0; }
.card { border-radius: 16px; overflow: hidden; background: #ffffff; border: 3px solid var(--accent); }
.card .verdict { background: var(--accent); padding: 22px 24px; }
.card .verdict h2 { font-size: 2.1rem; line-height: 1.2; margin: 0; color: #ffffff !important; }
.card .verdict p { font-size: 1.15rem; margin: 6px 0 0; color: #ffffff !important; }
.card .advice { padding: 16px 24px; }
.card .advice h3, .card .advice li { color: #1d2b22 !important; }
.card .advice h3 { margin: 0 0 8px; font-size: 1.2rem; }
.card .advice ul { margin: 0; padding-left: 20px; list-style: disc; }
.card .advice li { font-size: 1.05rem; margin-bottom: 6px; }
.card .note { color: #5b665e !important; font-size: 0.9rem; margin-top: 12px; }
.healthy { --accent: #23713a; }
.disease { --accent: #a82e24; }
.unsure { --accent: #855d00; }
.blurry { --accent: #b04a0b; }
.empty { --accent: #47604f; }
"""

STYLE = {"css": CSS, "theme": gr.themes.Soft(primary_hue="green")}
NEW_GRADIO = int(gr.__version__.split(".")[0]) >= 6   # Gradio 6 takes css and theme in launch()

def build_app():
    """Builds the Gradio page."""

    with gr.Blocks(title=TITLE, **({} if NEW_GRADIO else STYLE)) as app:
        gr.Markdown(f"# 🌿 {TITLE}\n{DESCRIPTION}", elem_id="header")

        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Leaf photo")
                button = gr.Button("Analyze", variant="primary", size="lg")

            with gr.Column():
                output = gr.HTML(placeholder())

        button.click(analyze, inputs=image, outputs=output)
        image.clear(placeholder, outputs=output)
        image.upload(placeholder, outputs=output)

    return app

# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("Loading model...")
    load_model()

    app = build_app()
    app.launch(server_name=SERVER_NAME, server_port=SERVER_PORT, share=SHARE, **(STYLE if NEW_GRADIO else {}))

if __name__ == "__main__":
    main()