import os
import json
import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify, send_from_directory

app = Flask(__name__)

MODEL_PATH  = os.path.join("model", "gesture_model.pkl")
LABELS_PATH = os.path.join("model", "labels.json")
SIGNS_DIR   = os.path.join("static", "signs")

model  = None
labels = []


def load_model():
    global model, labels
    if os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH):
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(LABELS_PATH) as f:
            labels = json.load(f)
        print(f"Model loaded. Classes: {labels}")
    else:
        print("No trained model found.")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    landmarks = data.get("landmarks")  # list of 63 floats from browser

    if not landmarks or len(landmarks) != 63:
        return jsonify({"error": "Invalid landmarks"}), 400

    if model is None or not labels:
        return jsonify({
            "letter": "?",
            "confidence": 0,
            "message": "Model not trained yet."
        })

    try:
        X          = np.array([landmarks])
        pred       = model.predict(X)[0]
        prob       = model.predict_proba(X)[0]
        confidence = float(prob[pred])
        letter     = labels[pred]
        return jsonify({"letter": letter, "confidence": round(confidence, 3)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/text-to-signs", methods=["POST"])
def text_to_signs():
    data = request.get_json()
    text = data.get("text", "").upper().strip()
    signs = []
    for ch in text:
        if ch.isalpha():
            jpg = os.path.join(SIGNS_DIR, f"{ch}.jpg")
            png = os.path.join(SIGNS_DIR, f"{ch}.png")
            if os.path.exists(jpg):
                signs.append({"char": ch, "url": f"/static/signs/{ch}.jpg"})
            elif os.path.exists(png):
                signs.append({"char": ch, "url": f"/static/signs/{ch}.png"})
            else:
                signs.append({"char": ch, "url": None})
        elif ch == " ":
            signs.append({"char": " ", "url": None})
    return jsonify({"signs": signs})


@app.route("/static/signs/<filename>")
def serve_sign(filename):
    return send_from_directory(SIGNS_DIR, filename)


if __name__ == "__main__":
    load_model()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)