"""Turn 21 MediaPipe hand landmarks into hand-size independent features."""
import numpy as np

FEATURES = ["thumb_index", "thumb_middle", "index_reach"]


def extract_features(pts):
    """pts: array (21, 2) in pixels. Distances are divided by palm length."""
    pts = np.asarray(pts, dtype=float)
    palm = np.linalg.norm(pts[0] - pts[9]) + 1e-6  # wrist -> middle knuckle
    pairs = [(4, 8), (4, 12), (8, 5)]
    return np.array([np.linalg.norm(pts[a] - pts[b]) / palm for a, b in pairs])
