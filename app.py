"""
app.py - Sign Language Translator (Flask backend)
Uses scikit-learn RandomForest — no TensorFlow required.
"""

import os
import cv2
import json
import base64
import pickle
import numpy as np
import mediapipe as mp
from flask import Flask, render_template, request, jsonify, send_from_directory

app = Flask(__name__)

MODEL_PATH  = os.path.join("model", "gesture_model.pkl")
LABELS_PATH = os.path.join("model", "labels.json")
SIGNS_DIR   = os.path.join("static", "signs")

from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarkerOptions
from mediapipe.tasks import python as mp_tasks

_base_options = mp_tasks.BaseOptions(
    model_asset_path=os.path.join("model", "hand_landmarker.task")
)
_options = HandLandmarkerOptions(
    base_options=_base_options,
    num_hands=1,
    min_hand_detection_confidence=0.6
)
hands_detector = vision.HandLandmarker.create_from_options(_options)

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
        print("No trained model found. Run model/train.py first.")


def extract_landmarks(hand_landmarks):
    coords = []
    for lm in hand_landmarks:
        coords.extend([lm.x, lm.y, lm.z])
    return coords


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No image provided"}), 400

    try:
        img_data  = data["image"].split(",")[1] if "," in data["image"] else data["image"]
        img_bytes = base64.b64decode(img_data)
        nparr     = np.frombuffer(img_bytes, np.uint8)
        frame     = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = hands_detector.detect(mp_image)

        if not result.hand_landmarks:
            return jsonify({"letter": None, "confidence": 0, "hand_detected": False})

        landmarks = extract_landmarks(result.hand_landmarks[0])

        lm_list = [
            {"x": round(lm.x, 4), "y": round(lm.y, 4)}
            for lm in result.hand_landmarks[0]
        ]

        if model is None or not labels:
            return jsonify({
                "letter": "?",
                "confidence": 0,
                "hand_detected": True,
                "landmarks": lm_list,
                "message": "Model not trained yet. Run model/train.py first."
            })

        X    = np.array([landmarks])
        pred = model.predict(X)[0]
        prob = model.predict_proba(X)[0]
        confidence = float(prob[pred])
        letter     = labels[pred]

        return jsonify({
            "letter":       letter,
            "confidence":   round(confidence, 3),
            "hand_detected": True,
            "landmarks":    lm_list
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
    import os
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
