"""
app.py - Sign Language Translator (Flask backend)
No OpenCV on server — uses Pillow + numpy for image decoding.
MediaPipe new Tasks API compatible.
"""

import os
import json
import base64
import pickle
import numpy as np
import urllib.request
from PIL import Image
import io
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from flask import Flask, render_template, request, jsonify, send_from_directory

app = Flask(__name__)

MODEL_PATH  = os.path.join("model", "gesture_model.pkl")
LABELS_PATH = os.path.join("model", "labels.json")
SIGNS_DIR   = os.path.join("static", "signs")
TASK_FILE   = os.path.join("model", "hand_landmarker.task")
TASK_URL    = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

model    = None
labels   = []
detector = None


def ensure_task_model():
    if not os.path.exists(TASK_FILE):
        print("Downloading MediaPipe hand landmarker model...")
        os.makedirs("model", exist_ok=True)
        urllib.request.urlretrieve(TASK_URL, TASK_FILE)
        print("Downloaded.")


def init_detector():
    global detector
    ensure_task_model()
    base_options = mp_python.BaseOptions(model_asset_path=TASK_FILE)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
        running_mode=vision.RunningMode.IMAGE
    )
    detector = vision.HandLandmarker.create_from_options(options)
    print("MediaPipe detector ready.")


def load_model():
    global model, labels
    if os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH):
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(LABELS_PATH) as f:
            labels = json.load(f)
        print(f"Model loaded. Classes: {labels}")
    else:
        print("No trained model found. Run model/train.py locally first.")


def extract_landmarks(hand_landmarks):
    coords = []
    for lm in hand_landmarks:
        coords.extend([lm.x, lm.y, lm.z])
    return coords


def decode_image(b64_string):
    """Decode base64 image to numpy RGB array using Pillow (no OpenCV needed)."""
    if "," in b64_string:
        b64_string = b64_string.split(",")[1]
    img_bytes = base64.b64decode(b64_string)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return np.array(pil_img)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No image provided"}), 400

    try:
        rgb_array = decode_image(data["image"])
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_array)
        result    = detector.detect(mp_image)

        if not result.hand_landmarks:
            return jsonify({"letter": None, "confidence": 0, "hand_detected": False})

        landmarks = extract_landmarks(result.hand_landmarks[0])
        lm_list   = [{"x": round(l.x, 4), "y": round(l.y, 4)} for l in result.hand_landmarks[0]]

        if model is None or not labels:
            return jsonify({
                "letter": "?",
                "confidence": 0,
                "hand_detected": True,
                "landmarks": lm_list,
                "message": "Model not trained yet. Run model/train.py locally first."
            })

        X          = np.array([landmarks])
        pred       = model.predict(X)[0]
        prob       = model.predict_proba(X)[0]
        confidence = float(prob[pred])
        letter     = labels[pred]

        return jsonify({
            "letter":        letter,
            "confidence":    round(confidence, 3),
            "hand_detected": True,
            "landmarks":     lm_list
        })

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
    init_detector()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)