# HaemoScan AI — Fingerprint Blood Group Prediction

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/sathvikavadugula/haemoscan-blood-group-ai)

A full-stack machine learning and computer vision web application built with **FastAPI**, **OpenCV**, **Scikit-learn**, and **TensorFlow** to analyze fingerprint images, visualize a 7-stage biometric preprocessing pipeline, benchmark multiple ML models, and serve an interactive dark-mode dashboard.

> **Disclaimer:** Fingerprint-based blood group prediction is not clinically validated for real-world medical diagnostics. This project uses a synthetic dermatoglyphic dataset (`dataset/images/`) for educational ML and computer-vision demonstration. Always rely on standard laboratory serological tests for medical blood typing.

---

## Features

- **Fingerprint Quality Gate:** Uses dynamic contrast, Sobel gradient energy, and 2D FFT ridge-band periodicity checks to automatically reject blank, blurry, or non-fingerprint images.
- **7-Stage Image Preprocessing & Attribution Pipeline:**
  1. Grayscale normalization (`128×128`)
  2. CLAHE local contrast enhancement
  3. 8-angle Gabor filter bank ridge enhancement
  4. Adaptive Gaussian binarization
  5. Morphological skeletonization (`1px` ridge thinning)
  6. Crossing-Number minutiae detection (ridge endings & bifurcations)
  7. Grad-CAM activation heatmap (`last_conv`)
- **Multi-Model Benchmarking:** Trains and evaluates **Custom CNN**, **Random Forest (Gabor + FFT + Minutiae features)**, and **RBF SVM** on the same train/val/test split, reporting Accuracy, Macro F1, Macro/Weighted ROC-AUC, One-vs-Rest ROC curves, and Confusion Matrix.
- **Single & Multi-Finger Ensemble Voting:** Upload 1 fingerprint or combine 2–5 fingers via probability soft-voting, with low-confidence guardrails (`< 60%`).
- **Live Camera Capture & Printable Reports:** Capture images from webcam and export HTML or print-to-PDF reports.
- **Persistent SQLite Scan History:** Tracks scans in `history.db` with CSV export (`/api/history/export`).

---

## Project Structure

```text
BLOOD GRP PREDICTION/
├── generate_dataset.py     # Synthetic fingerprint & metadata generator
├── preprocess.py           # Quality gate, CLAHE, Gabor, skeleton, minutiae, features
├── train.py                # Trains Custom CNN, Random Forest, SVM + EDA + metrics
├── app.py                  # FastAPI server + Grad-CAM + SQLite history
├── run_app.py              # One-command launcher
├── static/
│   ├── index.html          # Interactive dashboard UI
│   ├── css/style.css       # Dark-mode styling & print layout
│   ├── js/app.js           # Upload, multi-finger, camera, Chart.js, history
│   ├── samples/            # 8 sample fingerprint templates (A+ through O-)
│   └── images/             # Generated EDA & evaluation charts
├── tests/test_app.py       # Automated pytest suite
├── requirements.txt
└── Dockerfile
```

---

## Quick Start

```powershell
pip install -r requirements.txt
python generate_dataset.py
python train.py
python run_app.py
```

Then open **http://127.0.0.1:8000**.

### Retrain on Your Own Labeled Dataset

Organize fingerprint images into subfolders by blood group (`A+/`, `A-/`, `B+/`, `B-/`, `AB+/`, `AB-/`, `O+/`, `O-/`) and run:

```powershell
python train.py --data-dir path/to/your_dataset
```

### Run Automated Tests

```powershell
pytest -v
```
