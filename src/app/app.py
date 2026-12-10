"""app.py Gradio demo: upload a leaf photo, get the disease, the confidence, or a "not sure" / "blurry" message."""

# ============================================================
# 1. IMPORTS
# ============================================================

import gradio as gr

from predict import load_model, predict, split_name

# ============================================================
# 2. SETTINGS
# ============================================================

TITLE = "LeafMorphix"
DESCRIPTION = (
    "Upload a photo of one leaf (apple, corn, potato, tomato or grape). "
    "The model shows the most likely disease, or asks for a better photo if it is not sure."
)

SERVER_NAME = "127.0.0.1"
SERVER_PORT = 7860
SHARE = False

ICONS = {"ok": "✅", "not_sure": "❓", "blurry": "⚠️"}

# ============================================================
# 3. ANSWER FORMATTING
# ============================================================

def format_details(result):
    """Short technical line under the answer: confidence, threshold and blur score."""

    parts = []
    if result["confidence"] is not None:
        parts.append(f"confidence {result['confidence']:.2f}")
    parts.append(f"threshold {result['threshold']:.2f}")
    parts.append(f"blur score {result['blur_score']:.0f}")
    return " · ".join(parts)

def format_top(result):
    """Top classes as {name: probability} for gr.Label.

    Shown only when status is 'ok': for 'not_sure' the closest classes
    must not look like an answer, and for 'blurry' the model was not run."""

    if result["status"] != "ok":
        return None

    top = {}
    for item in result["top"]:
        crop, disease = split_name(item["label"])
        top[f"{crop}: {disease}"] = item["probability"]
    return top

# ============================================================
# 4. APP LOGIC
# ============================================================

def analyze(image):
    """Runs predict() for one uploaded photo. Returns (message, details, top classes)."""

    if image is None:
        return "Please upload a photo of a leaf.", "", None

    try:
        result = predict(image)
    except Exception as error:
        return f"Something went wrong: {error}", "", None

    message = f"### {ICONS[result['status']]} {result['message']}"
    return message, format_details(result), format_top(result)

# ============================================================
# 5. INTERFACE
# ============================================================

def build_app():
    """Builds the Gradio page."""

    with gr.Blocks(title=TITLE) as app:
        gr.Markdown(f"# {TITLE}\n{DESCRIPTION}")

        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Leaf photo")
                button = gr.Button("Analyze", variant="primary")

            with gr.Column():
                message = gr.Markdown()
                details = gr.Markdown()
                top = gr.Label(num_top_classes=3, label="Closest classes")

        button.click(analyze, inputs=image, outputs=[message, details, top])

    return app

# ============================================================
# 6. MAIN
# ============================================================

def main():

    print("Loading model...")
    load_model()

    app = build_app()
    app.launch(server_name=SERVER_NAME, server_port=SERVER_PORT, share=SHARE)

if __name__ == "__main__":
    main()