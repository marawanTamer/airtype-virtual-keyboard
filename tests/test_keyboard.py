from model.keyboard import Typist, key_at, layout


def test_layout_lookup():
    keys = layout(960, 720)
    label, x1, y1, x2, y2 = keys[10]
    assert key_at(keys, (x1 + x2) // 2, (y1 + y2) // 2) == label == "Q"


def test_pinch_types_once_until_released():
    t = Typist(mode="pinch")
    for i, p in enumerate([0.9, 0.9, 0.9, 0.1, 0.9]):
        t.update("A", p, now=i)
    assert t.text == "AA"


def test_hover_needs_dwell():
    t = Typist(mode="hover", dwell=1.0)
    for now in [0, 0.5, 1.1, 2.5]:
        t.update("B", 0, now=now)
    assert t.text == "B"
