import io
import os
import sys
import numpy as np
import cv2
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app import app
from cnn_runtime import WEIGHTS_PATH, NumpyCNNModel
from preprocess import (
    check_fingerprint_quality,
    extract_classical_features,
    preprocess_image_pipeline,
)


def _encode_png(arr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


def test_preprocessing_and_features_on_sample():
    sample_path = os.path.join("static", "samples", "sample_A_pos.png")
    assert os.path.exists(sample_path)
    stages = preprocess_image_pipeline(sample_path)

    for key in ("original", "enhanced", "gabor", "binarized", "skeletonized", "minutiae"):
        assert key in stages
        assert stages[key].shape[:2] == (128, 128)

    quality = check_fingerprint_quality(stages["original"], stages["enhanced"])
    assert quality["is_valid"] is True
    assert quality["quality_score"] > 0.5

    feats = extract_classical_features(stages)
    assert feats.shape == (44,)


def test_quality_gate_rejects_non_fingerprints():
    blank = np.full((128, 128), 245, dtype=np.uint8)
    noise = np.random.default_rng(7).integers(0, 255, (128, 128), dtype=np.uint8)

    for img in (blank, noise):
        stages = preprocess_image_pipeline(img)
        q = check_fingerprint_quality(stages["original"], stages["enhanced"])
        assert q["is_valid"] is False


def test_api_endpoints_and_predictions():
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/api/metrics").status_code == 200
    assert client.get("/api/eda").status_code == 200

    # Valid sample prediction
    sample_path = os.path.join("static", "samples", "sample_O_pos.png")
    with open(sample_path, "rb") as f:
        res = client.post("/api/predict", files={"file": ("sample_O_pos.png", f, "image/png")})
    assert res.status_code == 200
    data = res.json()
    assert data["prediction"] == "O+"
    assert 0.0 <= data["confidence"] <= 1.0
    assert len(data["images"]) == 7
    assert "CNN" in data["consensus"]

    # Non-fingerprint rejection (HTTP 422)
    blank_bytes = _encode_png(np.full((128, 128), 240, dtype=np.uint8))
    rej = client.post("/api/predict", files={"file": ("blank.png", io.BytesIO(blank_bytes), "image/png")})
    assert rej.status_code == 422

    # Multi-finger ensemble prediction
    sample_2 = os.path.join("static", "samples", "sample_O_pos.png")
    with open(sample_path, "rb") as f1, open(sample_2, "rb") as f2:
        mres = client.post(
            "/api/predict-multi",
            files=[
                ("files", ("f1.png", f1, "image/png")),
                ("files", ("f2.png", f2, "image/png")),
            ],
        )
    assert mres.status_code == 200
    mdata = mres.json()
    assert mdata["fingers_analyzed"] == 2
    assert mdata["prediction"] == "O+"

    # History & CSV export
    hres = client.get("/api/history")
    assert hres.status_code == 200
    assert hres.json()["total"] >= 2

    csv_res = client.get("/api/history/export")
    assert csv_res.status_code == 200
    assert "prediction" in csv_res.text


def test_numpy_cnn_weights_exist_and_predict():
    assert os.path.exists(WEIGHTS_PATH)
    np_model = NumpyCNNModel(WEIGHTS_PATH)
    stages = preprocess_image_pipeline(os.path.join("static", "samples", "sample_A_pos.png"))
    inp = (stages["enhanced"].astype(np.float32) / 255.0)[None, ..., None]
    probs, cam = np_model.forward_with_cam(inp)
    assert probs.shape == (8,)
    assert abs(float(np.sum(probs)) - 1.0) < 1e-4
    assert cam.shape == (16, 16)
