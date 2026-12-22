<div align="center">

# ⌨️ AirType

**A virtual on-screen keyboard you control with your finger through a webcam.**

![OpenCV](https://img.shields.io/badge/OpenCV-vision-5C3EE8?logo=opencv&logoColor=white)
![WebRTC](https://img.shields.io/badge/WebRTC-live%20video-333333?logo=webrtc&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hands-00A67E)
![scikit-learn](https://img.shields.io/badge/scikit--learn-click%20model-F7931E?logo=scikitlearn&logoColor=white)

[Features](#features) | [Tech stack](#tech-stack) | [How it works](#how-it-works) | [Run locally](#run-locally) | [Model](#model-and-dataset) | [Team](#team)

</div>

## Overview

AirType draws a keyboard over your live camera feed. MediaPipe finds 21 hand landmarks, your index fingertip acts as the cursor, and you press a key by **pinching** or by **hovering** over it.

## Features

- Real-time typing in the browser (WebRTC)
- Two activation modes: ML pinch detection and dwell (hover)
- Hand-size independent features (distances divided by palm length)
- Cursor smoothing, hysteresis and cooldown to prevent jitter and double typing
- Calibration sliders, text download, and a single-photo test tab

## Tech stack

| Layer | Technology | Used for |
|---|---|---|
| Language | 🐍 Python | The whole project |
| Web app | 🎈 Streamlit | User interface and calibration controls |
| Live video | 📡 streamlit-webrtc, PyAV | Webcam streaming in the browser |
| Hand tracking | ✋ MediaPipe Hands | 21 hand landmarks |
| Computer vision | 👁️ OpenCV | Frame processing and keyboard drawing |
| Machine learning | 🤖 scikit-learn | Pinch classifier, tuning and evaluation |
| Data | 🔢 NumPy, pandas | Feature extraction and analysis |
| Visualization | 📊 Matplotlib | Plots in the notebook |
| Model export | 💾 Joblib | Saving `click_model.pkl` |
| Experiments | 📓 Jupyter Notebook | Full training pipeline |
| Testing | ✅ pytest | Keyboard logic tests |

## How it works

```mermaid
flowchart LR
  A[Webcam frame] --> B[MediaPipe: 21 landmarks]
  B --> C[Fingertip smoothing] --> E[Key under finger]
  B --> D[3 distance features] --> F[Pinch classifier]
  E --> G[Typist: pinch or hover] --> H[Text]
  F --> G
```

## Controls

| Action | How |
|---|---|
| Move the cursor | Point with your index finger |
| Type a key (pinch mode) | Touch thumb to index, then release before the next key |
| Type a key (hover mode) | Hold your finger on the key |
| Add a space, delete, reset | `SPACE`, `BACK`, `CLEAR` |

## Run locally

Use Python 3.11 or 3.12.

```bash
git clone https://github.com/<your-username>/virtual-keyboard.git
cd virtual-keyboard
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the shown URL, press **START**, allow the camera.

## Demo

## Demo

Live app: [Open AirType](https://airtype-virtual-keyboard-bmizjyxq6ghnvfptqoucvf.streamlit.app/)

![AirType demo](assets/demo.png)

## Model and dataset

- **Hand landmarks:** pretrained MediaPipe Hands (no dataset required).
- **Click classifier:** logistic regression (baseline) compared with a tuned random forest, 5-fold CV.
- **Training data:** the included model was trained on **synthetic** pinch/open features.

| Test metric (synthetic data) | Score |
|---|---|
| Accuracy | 0.988 |
| F1 | 0.988 |

> These scores show that the pipeline works. They do not measure real-world accuracy.

### Train on your own hand (recommended)

```bash
pip install -r requirements-dev.txt
python collect_data.py                       # hold O (open) and P (pinch), Q to quit
jupyter notebook notebooks/virtual_keyboard.ipynb   # Run All, then update the table above
```

Record a few hundred samples of each class, from all team members, at different distances.

## Project structure

```text
├── app.py                  # Streamlit UI
├── collect_data.py         # Record real samples
├── model/
│   ├── preprocess.py       # Landmark features
│   ├── keyboard.py         # Layout and key activation
│   ├── predict.py          # inference()
│   └── click_model.pkl     # Exported classifier
├── notebooks/virtual_keyboard.ipynb
├── tests/test_keyboard.py
├── requirements.txt
└── packages.txt            # System libraries for Streamlit Cloud
```

## Tests

```bash
python -m pytest
```

## Deploy on Streamlit Cloud

1. Push to a public GitHub repo.
2. Create an app with `app.py` as the entry point and choose **Python 3.12** in advanced settings.

Some networks block direct WebRTC connections. If video never starts, try another network or add a TURN server.

## Limitations and future work

One hand only, English layout, and accuracy drops in poor light. Ideas: word suggestions, Arabic layout, latency measurement.

## Team

| Name | Role |
|---|---|
| **Marwan Tamer Eldeeb** | Developer: data and model, computer vision, Streamlit app, documentation |

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
