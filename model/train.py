"""
train.py - Collect hand landmark data and train gesture classifier
Compatible with mediapipe >= 0.10.30 (new API)

HOW TO USE:
1. Run: python model/train.py
2. Press a letter key (a-z) to start collecting that gesture
3. Hold the ASL gesture steady — collects 30 samples automatically
4. Press 'q' to quit and auto-train the model
5. Model saved to model/gesture_model.pkl
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components import containers
import numpy as np
import os
import json
import pickle
import urllib.request
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

DATA_FILE   = os.path.join(os.path.dirname(__file__), "gesture_data.json")
MODEL_FILE  = os.path.join(os.path.dirname(__file__), "gesture_model.pkl")
LABELS_FILE = os.path.join(os.path.dirname(__file__), "labels.json")
TASK_FILE   = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
SAMPLES_PER_LABEL = 30

# Download the MediaPipe hand landmarker model if not present
TASK_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

def ensure_task_model():
    if not os.path.exists(TASK_FILE):
        print("Downloading MediaPipe hand landmarker model (~25MB)...")
        urllib.request.urlretrieve(TASK_URL, TASK_FILE)
        print("Downloaded.\n")

def make_detector():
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
    return vision.HandLandmarker.create_from_options(options)

def extract_landmarks(hand_landmarks):
    coords = []
    for lm in hand_landmarks:
        coords.extend([lm.x, lm.y, lm.z])
    return coords

def draw_landmarks_cv(frame, landmarks_list):
    h, w = frame.shape[:2]
    connections = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12),
        (0,13),(13,14),(14,15),(15,16),
        (0,17),(17,18),(18,19),(19,20),
        (5,9),(9,13),(13,17)
    ]
    for lm in landmarks_list:
        pts = [(int((1-l.x)*w), int(l.y*h)) for l in lm]
        for a, b in connections:
            cv2.line(frame, pts[a], pts[b], (124, 106, 247), 2)
        for pt in pts:
            cv2.circle(frame, pt, 4, (62, 207, 207), -1)

def collect_data():
    data = {}
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE) as f:
            data = json.load(f)

    detector = make_detector()
    cap = cv2.VideoCapture(0)

    current_label = None
    sample_count  = 0
    collecting    = False

    print("=== SignBridge — Data Collector ===")
    print("Press any letter key (a-z) to collect that gesture.")
    print("Hold your hand in the ASL position for that letter.")
    print("Press 'q' to quit and train.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = detector.detect(mp_image)

        status = f"Label: {current_label or 'none'}  Samples: {sample_count}/{SAMPLES_PER_LABEL}"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 100), 2)

        if result.hand_landmarks:
            draw_landmarks_cv(frame, result.hand_landmarks)
            if collecting and current_label:
                landmarks = extract_landmarks(result.hand_landmarks[0])
                data.setdefault(current_label, []).append(landmarks)
                sample_count += 1
                if sample_count >= SAMPLES_PER_LABEL:
                    print(f"  Collected {SAMPLES_PER_LABEL} samples for '{current_label}'")
                    collecting    = False
                    current_label = None
                    sample_count  = 0
        else:
            cv2.putText(frame, "No hand", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 100, 255), 2)

        cv2.imshow("SignBridge — Collect Data (a-z to label, q to quit)", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC key
            break
        elif 97 <= key <= 122 or 65 <= key <= 90:  # a-z or A-Z
            current_label = chr(key).upper()
            sample_count  = len(data.get(current_label, []))
            collecting    = True
            print(f"Collecting '{current_label}'... ({sample_count} existing samples)")

    cap.release()
    cv2.destroyAllWindows()

    with open(DATA_FILE, "w") as f:
        json.dump(data, f)
    print(f"\nData saved → {DATA_FILE}")
    return data


def train(data):
    print("\n=== Training Random Forest model ===")
    X, y = [], []
    for label, samples in data.items():
        for s in samples:
            X.append(s)
            y.append(label)

    X  = np.array(X)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    with open(LABELS_FILE, "w") as f:
        json.dump(le.classes_.tolist(), f)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"Test accuracy: {acc:.2%}")

    with open(MODEL_FILE, "wb") as f:
        pickle.dump(clf, f)
    print(f"Model saved → {MODEL_FILE}")
    print(f"Labels: {le.classes_.tolist()}")


if __name__ == "__main__":
    data = collect_data()
    total = sum(len(v) for v in data.values())
    if total >= 10:
        train(data)
    else:
        print("Not enough data. Collect more samples first.")
