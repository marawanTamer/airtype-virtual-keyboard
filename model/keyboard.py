"""Keyboard layout, drawing, key activation and text state (no ML here)."""
import time

import cv2

ROWS = [list("1234567890"), list("QWERTYUIOP"), list("ASDFGHJKL"),
        list("ZXCVBNM,.?"), ["SPACE", "BACK", "CLEAR"]]


def layout(width, height):
    """Keys scaled to the frame, as (label, x1, y1, x2, y2)."""
    keys, key_h, top = [], int(height * 0.11), int(height * 0.36)
    unit, gap = width / 10, max(2, width // 200)
    for r, row in enumerate(ROWS):
        w = width / len(row) if len(row) < 9 else unit
        x0 = (width - w * len(row)) / 2
        y = top + r * key_h
        for i, label in enumerate(row):
            keys.append((label, int(x0 + i * w) + gap, y + gap,
                         int(x0 + (i + 1) * w) - gap, y + key_h - gap))
    return keys


def key_at(keys, x, y):
    for label, x1, y1, x2, y2 in keys:
        if x1 <= x <= x2 and y1 <= y <= y2:
            return label
    return None


def apply_key(text, key):
    if key == "SPACE":
        return text + " "
    if key == "BACK":
        return text[:-1]
    if key == "CLEAR":
        return ""
    return text + key


class Typist:
    """Decides when a key is pressed: 'pinch' (click) or 'hover' (dwell)."""

    def __init__(self, mode="pinch", dwell=1.0, threshold=0.6, cooldown=0.35):
        self.mode, self.dwell = mode, dwell
        self.threshold, self.cooldown = threshold, cooldown
        self.text, self.key, self.since = "", None, 0.0
        self.armed, self.last = True, float("-inf")

    def update(self, key, pinch_prob, now=None):
        """Feed one frame. Returns the key typed on this frame, or None."""
        now = time.monotonic() if now is None else now
        if key != self.key:
            self.key, self.since = key, now
            if self.mode == "hover":
                self.armed = True
        fire = False
        if self.mode == "pinch":
            if pinch_prob < self.threshold - 0.2:  # hysteresis: open to re-arm
                self.armed = True
            fire = self.armed and pinch_prob >= self.threshold
        elif self.armed and key:
            fire = now - self.since >= self.dwell
        if not (fire and key and now - self.last >= self.cooldown):
            return None
        self.armed, self.last = False, now
        self.text = apply_key(self.text, key)
        return key


def draw(frame, keys, hover=None, pressed=None):
    overlay = frame.copy()
    for label, x1, y1, x2, y2 in keys:
        color = (154, 238, 251) if label == pressed else (
            (90, 167, 201) if label == hover else (40, 21, 13))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    for _, x1, y1, x2, y2 in keys:  # thin gold frame
        cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 167, 201), 1, cv2.LINE_AA)
    scale = frame.shape[1] / 1100
    for label, x1, y1, x2, y2 in keys:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(frame, label, ((x1 + x2 - tw) // 2, (y1 + y2 + th) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (20, 16, 10) if label in (hover, pressed) else (220, 238, 245), 2, cv2.LINE_AA)
    return frame
