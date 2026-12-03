import argparse
import os
import threading
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request

# Model loading and preprocessing are shared with predict.py, so the command
# line and the web app always prepare images in exactly the same way.
from predict import (
    MODELS,
    ModelLoadError,
    load_model_and_classes,
    prepare_image,
    rank_scores,
    resolve_model_path,
)

# The web app uses the fine-tuned MobileNetV2 by default. Switch back with
# `python path.py --model original` or FLOWER_MODEL=original.
DEFAULT_MODEL = "finetuned"

MAX_IMAGE_BYTES = 12 * 1024 * 1024
# The request also carries form headers, so allow a little extra on top of
# the 12 MB image limit. The image itself is checked separately in /predict.
MAX_REQUEST_BYTES = MAX_IMAGE_BYTES + 256 * 1024

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bloom | Flower Classifier</title>
<style>
* { box-sizing: border-box; }
body {
    margin: 0; padding: 35px 18px; min-height: 100vh;
    background: #f4f7ef; color: #263b2c;
    font-family: Arial, sans-serif;
}
main { max-width: 900px; margin: auto; }
header { text-align: center; margin-bottom: 30px; }
header h1 { font-size: 40px; margin-bottom: 10px; }
header p { color: #68776b; line-height: 1.6; }
.layout {
    display: grid; grid-template-columns: 1fr 1fr; gap: 20px;
}
.card {
    background: white; padding: 24px; border-radius: 20px;
    box-shadow: 0 8px 30px #233b2410;
}
.drop {
    min-height: 270px; border: 2px dashed #a9bea7;
    border-radius: 15px; display: flex; flex-direction: column;
    align-items: center; justify-content: center; padding: 20px;
    text-align: center; cursor: pointer; background: #fbfcf9;
}
.drop.over { background: #eaf3e6; border-color: #326b40; }
#preview {
    max-width: 100%; max-height: 260px; object-fit: contain;
    border-radius: 10px; display: none; margin-bottom: 12px;
}
button, .browse {
    display: inline-block; border: 0; border-radius: 10px;
    padding: 13px 17px; font-weight: bold; cursor: pointer;
    text-align: center; font-size: 14px;
}
.browse { background: #e8f0e4; color: #315d3b; }
button { background: #315d3b; color: white; flex: 1; }
button:disabled { opacity: .45; cursor: not-allowed; }
.actions { display: flex; gap: 10px; margin-top: 15px; }
#fileInput { display: none; }
#status { color: #68776b; font-size: 13px; min-height: 20px; }
.empty { text-align: center; padding: 65px 15px; color: #718071; }
.empty .flower { font-size: 48px; }
#result { display: none; }
#predName { font-size: 34px; text-transform: capitalize; margin: 12px 0 5px; }
.muted { color: #718071; font-size: 14px; }
.score { margin: 16px 0; }
.scoretop { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 7px; text-transform: capitalize; }
.track { height: 9px; background: #edf0e9; border-radius: 10px; overflow: hidden; }
.bar { height: 100%; background: #52865b; width: 0; }
@media(max-width: 680px) {
    .layout { grid-template-columns: 1fr; }
    header h1 { font-size: 32px; }
}
</style>
</head>
<body>
<main>
<header>
    <div>🌿 BLOOM · FLOWER AI</div>
    <h1>Discover your flower</h1>
    <p>Upload a photo, drag an image, or copy a screenshot and paste it
    directly into this page using Ctrl + V.</p>
</header>
<div class="layout">
<section class="card">
    <h2>1. Choose an image</h2>
    <div class="drop" id="drop">
        <img id="preview" alt="Selected flower">
        <div id="dropText">
            <div style="font-size:42px">📷</div>
            <h3>Drop your image here</h3>
            <p>or paste a screenshot with Ctrl + V</p>
            <p class="muted">JPG, PNG, WEBP · Maximum 12 MB</p>
        </div>
    </div>
    <input id="fileInput" type="file" accept="image/*">
    <div class="actions">
        <label class="browse" for="fileInput">Browse image</label>
        <button id="predict" disabled>Identify flower →</button>
    </div>
    <p id="status" class="muted"></p>
</section>
<section class="card">
    <h2>2. Prediction</h2>
    <div id="empty" class="empty">
        <div class="flower">✿</div>
        <h3>Your result appears here</h3>
        <p>Choose an image and click Identify flower.</p>
    </div>
    <div id="result">
        <p class="muted">PREDICTED SPECIES</p>
        <h2 id="predName"></h2>
        <p id="confidence" class="muted"></p>
        <h3>Scores for all classes</h3>
        <div id="scores"></div>
    </div>
</section>
</div>
<p class="muted" style="text-align:center;margin-top:25px">
    Runs locally on your computer · Powered by your trained CNN
</p>
</main>
<script>
const drop = document.getElementById('drop');
const input = document.getElementById('fileInput');
const preview = document.getElementById('preview');
const dropText = document.getElementById('dropText');
const button = document.getElementById('predict');
const statusBox = document.getElementById('status');
let chosen = null;

function chooseFile(file) {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
        statusBox.textContent = 'Please select an image file.';
        return;
    }
    if (file.size > 12 * 1024 * 1024) {
        statusBox.textContent = 'Image exceeds the 12 MB limit.';
        return;
    }
    chosen = file;
    preview.src = URL.createObjectURL(file);
    preview.style.display = 'block';
    dropText.style.display = 'none';
    button.disabled = false;
    statusBox.textContent = 'Image ready for prediction.';
}

input.addEventListener('change', e => chooseFile(e.target.files[0]));

drop.addEventListener('click', e => {
    if (e.target === drop || e.target === dropText ||
        dropText.contains(e.target)) input.click();
});
['dragover', 'dragenter'].forEach(eventName =>
    drop.addEventListener(eventName, e => {
        e.preventDefault();
        drop.classList.add('over');
    })
);
['dragleave', 'drop'].forEach(eventName =>
    drop.addEventListener(eventName, e => {
        e.preventDefault();
        drop.classList.remove('over');
    })
);
drop.addEventListener('drop', e => chooseFile(e.dataTransfer.files[0]));

document.addEventListener('paste', e => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (const item of items) {
        if (item.type.startsWith('image/')) {
            chooseFile(item.getAsFile());
            statusBox.textContent = 'Screenshot pasted successfully.';
            break;
        }
    }
});

button.addEventListener('click', async () => {
    if (!chosen) return;
    button.disabled = true;
    button.textContent = 'Analyzing...';
    statusBox.textContent = 'Predicting with your local model...';
    try {
        const form = new FormData();
        form.append('image', chosen, chosen.name || 'pasted-image.png');
        const response = await fetch('/predict', {
            method: 'POST', body: form
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Prediction failed');

        document.getElementById('empty').style.display = 'none';
        document.getElementById('result').style.display = 'block';
        document.getElementById('predName').textContent = data.prediction;
        document.getElementById('confidence').textContent =
            'Model score: ' + data.confidence.toFixed(2) + '%';

        const scores = document.getElementById('scores');
        scores.innerHTML = '';
        data.scores.forEach(item => {
            const row = document.createElement('div');
            row.className = 'score';
            const top = document.createElement('div');
            top.className = 'scoretop';
            const name = document.createElement('span');
            name.textContent = item.name;
            const value = document.createElement('b');
            value.textContent = item.score.toFixed(2) + '%';
            top.append(name, value);

            const track = document.createElement('div');
            track.className = 'track';
            const bar = document.createElement('div');
            bar.className = 'bar';
            bar.style.width = item.score + '%';
            track.appendChild(bar);
            row.append(top, track);
            scores.appendChild(row);
        });
        statusBox.textContent = 'Prediction complete.';
    } catch (error) {
        statusBox.textContent = error.message;
    } finally {
        button.disabled = false;
        button.textContent = 'Identify flower →';
    }
});
</script>
</body>
</html>
"""


class ModelStore:
    """Holds the app's model. It is loaded once, on first use; the lock stops
    two requests loading it at the same time."""

    def __init__(self, model_path):
        self.path = Path(model_path)
        self.model = None
        self.class_names = []
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self.model is None:
                self.model, self.class_names = load_model_and_classes(self.path)
        return self.model, self.class_names


def default_model_path():
    """The model chosen by FLOWER_MODEL, or the fine-tuned MobileNetV2."""
    return resolve_model_path(os.environ.get("FLOWER_MODEL", DEFAULT_MODEL))


def create_app(model_path=None):
    """Create the web app for one model (default: see default_model_path).

    The model is not loaded here but on the first prediction, so creating
    the app is cheap. Call app.extensions["flower_model"].load() to load it
    up front.
    """
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES
    store = ModelStore(model_path if model_path is not None else default_model_path())
    app.extensions["flower_model"] = store

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="Image is too large. Maximum size is 12 MB."), 413

    @app.get("/")
    def home():
        return render_template_string(HTML)

    @app.post("/predict")
    def predict():
        # Reading request.files is kept outside the try blocks: if the upload
        # is over the size limit, Flask raises a 413 error here, and it must
        # reach the 413 handler instead of being reported as a bad image.
        uploaded = request.files.get("image")
        if uploaded is None or not uploaded.filename:
            return jsonify(error="Please select an image."), 400
        data = uploaded.read()
        if len(data) > MAX_IMAGE_BYTES:
            return too_large(None)

        try:
            model, class_names = store.load()
        except ModelLoadError as error:
            return jsonify(error=str(error)), 500

        try:
            batch = prepare_image(data)
        except Exception as error:
            # Unreadable, corrupt or oversized-in-pixels files (Pillow and
            # TensorFlow raise different error types depending on the problem).
            app.logger.info("Rejected upload %s: %r", uploaded.filename, error)
            return jsonify(
                error="This file is not a supported image. Please use JPG, PNG or WEBP."
            ), 400

        try:
            scores = rank_scores(model, class_names, batch)
        except Exception:
            app.logger.exception("Prediction failed")
            return jsonify(error="Prediction failed. Check the server console."), 500

        best_name, best_score = scores[0]
        return jsonify(
            prediction=best_name,
            confidence=best_score * 100,
            scores=[{"name": name, "score": score * 100} for name, score in scores],
            model=store.path.name,
        )

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flower classifier web app.")
    parser.add_argument(
        "--model", default=None,
        help=f"One of {', '.join(MODELS)} or a .keras file "
             f"(default: {DEFAULT_MODEL}, or FLOWER_MODEL if set)",
    )
    # On macOS the AirPlay Receiver also listens on port 5000; if the page
    # does not open, use another port, e.g. --port 5001.
    parser.add_argument("--port", type=int, default=5000,
                        help="Port for the web app (default: 5000)")
    args = parser.parse_args()

    app = create_app(resolve_model_path(args.model) if args.model else None)
    store = app.extensions["flower_model"]
    print("Starting Flower Species Classifier...")
    print(f"Loading model: {store.path.name}")
    try:
        store.load()
    except ModelLoadError as error:
        raise SystemExit(f"Error: {error}")
    print(f"Open http://127.0.0.1:{args.port} in your browser.")
    app.run(host="127.0.0.1", port=args.port, debug=False)
