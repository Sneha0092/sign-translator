# 🤟 SignBridge — Sign Language Translator

A full-stack web app that translates hand gestures to text (live via webcam) and text to ASL sign images.

---

## Project Structure

```
sign-translator/
├── app.py                  ← Flask backend (main server)
├── download_signs.py       ← One-time: downloads ASL A-Z images
├── requirements.txt
├── model/
│   ├── train.py            ← Collect gesture data + train ML model
│   ├── gesture_data.json   ← Created after data collection
│   ├── gesture_model.h5    ← Created after training
│   └── labels.json         ← Created after training
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   └── signs/              ← A.jpg ... Z.jpg (ASL alphabet images)
└── templates/
    └── index.html
```

---

## Setup Instructions

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Download ASL sign images (for Text → Sign tab)
```bash
python download_signs.py
```
If the download fails, manually add `A.jpg` to `Z.jpg` in `static/signs/`.  
Get images from Kaggle: https://www.kaggle.com/datasets/grassknoted/asl-alphabet

### Step 3 — Collect gesture data and train the model
```bash
python model/train.py
```
- A webcam window opens
- Press a letter key (e.g. `a`) to start recording that gesture
- Hold your hand in the ASL position for that letter
- It collects 30 samples automatically, then waits for the next key
- Press `q` when done — the model trains automatically
- **Tip:** Collect at least 5–10 letters for a good demo

### Step 4 — Run the app
```bash
python app.py
```
Open http://localhost:5000 in your browser.

---

## How It Works

### Hand → Text (Tab 1)
1. Click **Start Camera**
2. Show an ASL letter gesture to the webcam
3. MediaPipe detects 21 hand landmarks
4. ML model classifies the landmarks → predicts the letter
5. Hold gesture steady for ~1 second to auto-add to word builder

### Text → Sign (Tab 2)
1. Type any word or sentence
2. Click **Translate to Signs**
3. Each letter maps to its ASL sign image
4. Signs animate sequentially with configurable speed

---

## Tech Stack
| Layer | Technology |
|-------|-----------|
| Backend | Python, Flask |
| Hand detection | MediaPipe |
| ML model | TensorFlow / Keras |
| Video capture | OpenCV |
| Frontend | HTML, CSS, Vanilla JS |
| Deployment | Render.com (see below) |

---

## Deploy to Render.com

1. Push to GitHub
2. New Web Service → connect repo
3. Build command: `pip install -r requirements.txt`
4. Start command: `python app.py`
5. Add env var: `PORT=10000`
6. Update `app.run()` in app.py:
   ```python
   import os
   app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
   ```

> Note: Upload your trained `model/gesture_model.h5` and `model/labels.json` to the repo before deploying.

---

## Extending the Project
- Add word-level recognition (not just letters)
- Support multiple hand signs per word using a sequence model (LSTM)
- Add Indian Sign Language (ISL) support
- Add text-to-speech for predicted text
