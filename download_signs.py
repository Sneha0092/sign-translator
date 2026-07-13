"""
generate_signs.py - Generates placeholder ASL sign images for A-Z
No internet needed. Creates clean letter cards in static/signs/
"""

import os
import cv2
import numpy as np

SIGNS_DIR = os.path.join("static", "signs")
os.makedirs(SIGNS_DIR, exist_ok=True)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# ASL fingerspelling hint text per letter (brief cue)
HINTS = {
    "A": "Fist, thumb\nto side",
    "B": "Fingers up,\nthumb across",
    "C": "Curved hand\nlike a C",
    "D": "Index up,\nothers touch thumb",
    "E": "Fingers bent,\nthumb tucked",
    "F": "OK sign\nwith index+thumb",
    "G": "Point sideways\nwith index",
    "H": "Two fingers\npoint sideways",
    "I": "Pinky up,\nfist",
    "J": "Pinky up,\ndraw J",
    "K": "Index+middle up,\nthumb between",
    "L": "L-shape:\nindex up, thumb out",
    "M": "Three fingers\nover thumb",
    "N": "Two fingers\nover thumb",
    "O": "All fingers\ncurved to O",
    "P": "K shape\npointing down",
    "Q": "G shape\npointing down",
    "R": "Cross index\nover middle",
    "S": "Fist, thumb\nover fingers",
    "T": "Thumb between\nindex+middle",
    "U": "Index+middle\nup together",
    "V": "Peace sign\nV shape",
    "W": "Three fingers\nspread up",
    "X": "Index finger\nhooked/bent",
    "Y": "Thumb+pinky\nout (hang loose)",
    "Z": "Index draws\nZ in air",
}

print("Generating ASL sign images...")

for letter in LETTERS:
    out_path = os.path.join(SIGNS_DIR, f"{letter}.jpg")

    # Create 200x200 image
    img = np.ones((200, 200, 3), dtype=np.uint8) * 22  # dark bg

    # Gradient accent bar at top
    for x in range(200):
        ratio = x / 200
        r = int(124 * (1 - ratio) + 62 * ratio)
        g = int(106 * (1 - ratio) + 207 * ratio)
        b = int(247 * (1 - ratio) + 207 * ratio)
        img[0:6, x] = [b, g, r]

    # Big letter
    cv2.putText(img, letter,
                (55, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                4.0, (220, 220, 230), 5, cv2.LINE_AA)

    # Hint text (multi-line)
    hint = HINTS.get(letter, "")
    lines = hint.split("\n")
    y0 = 150
    for line in lines:
        cv2.putText(img, line.strip(),
                    (10, y0),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (140, 150, 170), 1, cv2.LINE_AA)
        y0 += 16

    # Border
    cv2.rectangle(img, (0, 0), (199, 199), (50, 50, 70), 1)

    cv2.imwrite(out_path, img)
    print(f"  {letter} — created")

print(f"\nDone! {len(LETTERS)} sign images saved to {SIGNS_DIR}/")
print("\nTip: Replace any image with a real ASL photo named A.jpg, B.jpg etc.")
print("Real images: https://www.kaggle.com/datasets/grassknoted/asl-alphabet")
