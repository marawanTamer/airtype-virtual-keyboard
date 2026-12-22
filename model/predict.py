"""Load the exported click model and run inference on a camera frame."""
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np

from .keyboard import draw, key_at, layout
from .preprocess import extract_features

MODEL_PATH = Path(__file__).with_name("click_model.pkl")


class HandPredictor:
    def __init__(self, static=False):
        self.clf = joblib.load(MODEL_PATH)
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=static, max_num_hands=1, model_complexity=0,
            min_detection_confidence=0.6, min_tracking_confidence=0.5)
        self.tip = None

    def inference(self, frame, smoothing=0.5):
        """frame: BGR image, already mirrored. Returns dict or None."""
        h, w = frame.shape[:2]
        result = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not result.multi_hand_landmarks:
            self.tip = None
            return None
        pts = np.array([(p.x * w, p.y * h)
                        for p in result.multi_hand_landmarks[0].landmark])
        tip = pts[8]
        if self.tip is not None:  # exponential smoothing against jitter
            tip = smoothing * self.tip + (1 - smoothing) * tip
        self.tip = tip
        prob = self.clf.predict_proba(extract_features(pts).reshape(1, -1))[0, 1]
        return {"tip": (int(tip[0]), int(tip[1])), "pinch_prob": float(prob)}


def process_frame(frame, predictor, typist, smoothing=0.5):
    """One full step: detect, find key, maybe type, draw."""
    keys = layout(frame.shape[1], frame.shape[0])
    found = predictor.inference(frame, smoothing)
    hover = key_at(keys, *found["tip"]) if found else None
    pressed = typist.update(hover, found["pinch_prob"] if found else 0.0)
    draw(frame, keys, hover, pressed)
    if found:
        cv2.circle(frame, found["tip"], 10, (255, 0, 255), -1)
    cv2.putText(frame, typist.text[-30:] + "_", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    return frame, hover, found
