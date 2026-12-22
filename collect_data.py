"""Record real samples. Hold O for 'open', P for 'pinch', Q to quit."""
import csv
from pathlib import Path

import cv2
import mediapipe as mp

from model.preprocess import FEATURES, extract_features

path = Path("data/pinch.csv")
path.parent.mkdir(exist_ok=True)
new = not path.exists()
cam = cv2.VideoCapture(0)
counts = [0, 0]
with path.open("a", newline="") as f, mp.solutions.hands.Hands(max_num_hands=1) as hands:
    writer = csv.writer(f)
    if new:
        writer.writerow(FEATURES + ["label"])
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if res.multi_hand_landmarks and key in (ord("o"), ord("p")):
            pts = [(p.x * w, p.y * h) for p in res.multi_hand_landmarks[0].landmark]
            label = int(key == ord("p"))
            writer.writerow([*extract_features(pts), label])
            counts[label] += 1
        cv2.putText(frame, f"open={counts[0]} pinch={counts[1]}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("collect", frame)
cam.release()
cv2.destroyAllWindows()
