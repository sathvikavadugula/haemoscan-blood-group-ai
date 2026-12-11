import csv
import io
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from cnn_runtime import WEIGHTS_PATH, NumpyCNNModel, overlay_cam
from preprocess import (
    check_fingerprint_quality,
    estimate_ridge_metrics,
    extract_classical_features,
    preprocess_image_pipeline,
)

app = FastAPI(title="HaemoScan AI - Fingerprint Blood Group Prediction")

os.makedirs("static/temp", exist_ok=True)
os.makedirs("static/samples", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

MODEL = None
GRAD_MODEL = None
NP_MODEL = None
RF_MODEL = None
SVM_MODEL = None

MODEL_PATH = "static/blood_group_model.keras"
RF_PATH = "static/rf_model.joblib"
SVM_PATH = "static/svm_model.joblib"
METRICS_PATH = "static/metrics_report.json"
EDA_PATH = "static/eda_summary.json"
DB_PATH = "history.db"
BLOOD_GROUPS = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                mode TEXT NOT NULL,
                filenames TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                quality_score REAL NOT NULL,
                ridge_count INTEGER NOT NULL,
                ridge_density REAL NOT NULL,
                ridge_endings INTEGER NOT NULL,
                bifurcations INTEGER NOT NULL,
                consensus TEXT NOT NULL
            )
            """
        )
        conn.commit()


def log_scan(
    mode: str,
    filenames: str,
    prediction: str,
    confidence: float,
    quality_score: float,
    ridge_count: int,
    ridge_density: float,
    ridge_endings: int,
    bifurcations: int,
    consensus: dict,
):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO scans (
                created_at, mode, filenames, prediction, confidence,
                quality_score, ridge_count, ridge_density, ridge_endings,
                bifurcations, consensus
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                mode,
                filenames,
                prediction,
                round(confidence, 4),
                round(quality_score, 3),
                int(ridge_count),
                round(ridge_density, 3),
                int(ridge_endings),
                int(bifurcations),
                json.dumps(consensus),
            ),
        )
        conn.commit()


def get_models():
    """Lazy-loads lightweight NumPy CNN (or TensorFlow fallback), Random Forest, and SVM."""
    global MODEL, GRAD_MODEL, NP_MODEL, RF_MODEL, SVM_MODEL

    if NP_MODEL is None and os.path.exists(WEIGHTS_PATH):
        NP_MODEL = NumpyCNNModel(WEIGHTS_PATH)

    if NP_MODEL is None and MODEL is None and os.path.exists(MODEL_PATH):
        import tensorflow as tf

        MODEL = tf.keras.models.load_model(MODEL_PATH)
        try:
            GRAD_MODEL = tf.keras.models.Model(
                inputs=MODEL.inputs,
                outputs=[MODEL.get_layer("last_conv").output, MODEL.output],
            )
        except Exception:
            GRAD_MODEL = None

    if RF_MODEL is None and os.path.exists(RF_PATH):
        RF_MODEL = joblib.load(RF_PATH)

    if SVM_MODEL is None and os.path.exists(SVM_PATH):
        SVM_MODEL = joblib.load(SVM_PATH)

    return NP_MODEL, MODEL, GRAD_MODEL, RF_MODEL, SVM_MODEL


def compute_gradcam_overlay(img_gray: np.ndarray, img_input: np.ndarray, class_idx: int) -> np.ndarray:
    np_model, _, grad_model, _, _ = get_models()
    if np_model is not None:
        _, cam = np_model.forward_with_cam(img_input, class_idx=class_idx)
        return overlay_cam(img_gray, cam)

    heatmap = None
    if grad_model is not None:
        try:
            import tensorflow as tf

            with tf.GradientTape() as tape:
                conv_outputs, predictions = grad_model(img_input, training=False)
                loss = predictions[:, class_idx]

            grads = tape.gradient(loss, conv_outputs)
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            conv_map = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
            cam = tf.squeeze(conv_map).numpy()
            cam = np.maximum(cam, 0)
            if np.max(cam) > 1e-8:
                cam = cam / np.max(cam)
                cam_resized = cv2.resize(cam, (img_gray.shape[1], img_gray.shape[0]))
                heatmap = np.uint8(255 * cam_resized)
        except Exception:
            heatmap = None

    if heatmap is None:
        gx = cv2.Sobel(img_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img_gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.GaussianBlur(np.hypot(gx, gy), (15, 15), 0)
        heatmap = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    img_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(img_bgr, 0.58, heatmap_color, 0.42, 0)


def _save_stage_images(req_id: str, stages: dict, heatmap_overlay: np.ndarray) -> dict[str, str]:
    paths = {
        "original": f"static/temp/{req_id}_original.png",
        "enhanced": f"static/temp/{req_id}_enhanced.png",
        "gabor": f"static/temp/{req_id}_gabor.png",
        "binarized": f"static/temp/{req_id}_binarized.png",
        "skeletonized": f"static/temp/{req_id}_skeletonized.png",
        "minutiae": f"static/temp/{req_id}_minutiae.png",
        "heatmap": f"static/temp/{req_id}_heatmap.png",
    }
    cv2.imwrite(paths["original"], stages["original"])
    cv2.imwrite(paths["enhanced"], stages["enhanced"])
    cv2.imwrite(paths["gabor"], stages["gabor"])
    cv2.imwrite(paths["binarized"], stages["binarized"])
    cv2.imwrite(paths["skeletonized"], stages["skeletonized"])
    cv2.imwrite(paths["minutiae"], stages["minutiae"])
    cv2.imwrite(paths["heatmap"], heatmap_overlay)
    return {k: f"/{v}" for k, v in paths.items()}


def _analyze_single_bytes(contents: bytes) -> dict:
    nparr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid image file format.")

    stages = preprocess_image_pipeline(img_bgr)
    quality = check_fingerprint_quality(stages["original"], stages["enhanced"])
    if not quality["is_valid"]:
        return {"valid": False, "quality": quality}

    np_model, model, _, rf_model, svm_model = get_models()
    if np_model is None and model is None:
        raise HTTPException(status_code=503, detail="Trained CNN model not found. Run train.py first.")

    ridge_info = estimate_ridge_metrics(stages["binarized"], stages["enhanced"])
    img_input = (stages["enhanced"].astype(np.float32) / 255.0)[None, ..., None]
    if np_model is not None:
        cnn_probs = np_model.predict_probs(img_input)
    else:
        cnn_probs = model.predict(img_input, verbose=0)[0]
    pred_idx = int(np.argmax(cnn_probs))
    pred_bg = BLOOD_GROUPS[pred_idx]

    consensus = {"CNN": pred_bg}
    if rf_model is not None or svm_model is not None:
        feats = extract_classical_features(stages)[None, :]
        if rf_model is not None:
            consensus["RandomForest"] = BLOOD_GROUPS[int(np.argmax(rf_model.predict_proba(feats)[0]))]
        if svm_model is not None:
            consensus["SVM"] = BLOOD_GROUPS[int(np.argmax(svm_model.predict_proba(feats)[0]))]

    heatmap_overlay = compute_gradcam_overlay(stages["original"], img_input, pred_idx)
    req_id = str(uuid.uuid4())
    image_urls = _save_stage_images(req_id, stages, heatmap_overlay)

    return {
        "valid": True,
        "quality": quality,
        "stages": stages,
        "ridge_info": ridge_info,
        "probs": cnn_probs,
        "prediction": pred_bg,
        "confidence": float(cnn_probs[pred_idx]),
        "consensus": consensus,
        "images": image_urls,
    }


@app.on_event("startup")
def startup_event():
    init_db()
    get_models()


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse("static/index.html")


@app.get("/api/metrics")
def get_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            return json.load(f)
    return {"status": "training", "message": "Model training in progress..."}


@app.get("/api/eda")
def get_eda():
    if os.path.exists(EDA_PATH):
        with open(EDA_PATH, "r") as f:
            return json.load(f)
    return {"status": "pending", "message": "EDA summary not generated yet."}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    res = _analyze_single_bytes(contents)

    if not res["valid"]:
        raise HTTPException(
            status_code=422,
            detail=f"Rejected ({res['quality']['reason']} Quality score: {res['quality']['quality_score']})",
        )

    pred_bg = res["prediction"]
    conf = res["confidence"]
    stages = res["stages"]
    ridge_info = res["ridge_info"]
    quality = res["quality"]

    init_db()
    log_scan(
        mode="single",
        filenames=file.filename or "upload.png",
        prediction=pred_bg,
        confidence=conf,
        quality_score=quality["quality_score"],
        ridge_count=ridge_info["ridge_count"],
        ridge_density=ridge_info["ridge_density"],
        ridge_endings=stages["ridge_endings"],
        bifurcations=stages["bifurcations"],
        consensus=res["consensus"],
    )

    return {
        "prediction": pred_bg,
        "abo_group": pred_bg[:-1],
        "rh_factor": "Positive (+)" if pred_bg.endswith("+") else "Negative (-)",
        "confidence": conf,
        "low_confidence": conf < 0.60,
        "quality_score": quality["quality_score"],
        "ridge_count": ridge_info["ridge_count"],
        "ridge_density": ridge_info["ridge_density"],
        "ridge_endings": stages["ridge_endings"],
        "bifurcations": stages["bifurcations"],
        "consensus": res["consensus"],
        "confidence_breakdown": {bg: float(p) for bg, p in zip(BLOOD_GROUPS, res["probs"].tolist())},
        "images": res["images"],
    }


@app.post("/api/predict-multi")
async def predict_multi(files: list[UploadFile] = File(...)):
    if not files or len(files) > 5:
        raise HTTPException(status_code=400, detail="Upload between 1 and 5 fingerprint images.")

    valid_results = []
    finger_summaries = []

    for f in files:
        contents = await f.read()
        res = _analyze_single_bytes(contents)
        if not res["valid"]:
            finger_summaries.append({
                "filename": f.filename,
                "status": "rejected",
                "reason": res["quality"]["reason"],
                "quality_score": res["quality"]["quality_score"],
            })
        else:
            valid_results.append((f.filename, res))
            finger_summaries.append({
                "filename": f.filename,
                "status": "valid",
                "prediction": res["prediction"],
                "confidence": res["confidence"],
                "quality_score": res["quality"]["quality_score"],
                "ridge_count": res["ridge_info"]["ridge_count"],
            })

    if not valid_results:
        raise HTTPException(
            status_code=422,
            detail="All uploaded images failed fingerprint quality checks. Please upload clear fingerprint scans.",
        )

    # Soft-vote average across valid fingers
    avg_probs = np.mean([r["probs"] for _, r in valid_results], axis=0)
    pred_idx = int(np.argmax(avg_probs))
    pred_bg = BLOOD_GROUPS[pred_idx]
    conf = float(avg_probs[pred_idx])

    # Representative visual stages from the highest-confidence valid finger
    best_name, best_res = max(valid_results, key=lambda item: item[1]["confidence"])
    avg_ridges = int(round(np.mean([r["ridge_info"]["ridge_count"] for _, r in valid_results])))
    avg_density = round(float(np.mean([r["ridge_info"]["ridge_density"] for _, r in valid_results])), 3)
    avg_quality = round(float(np.mean([r["quality"]["quality_score"] for _, r in valid_results])), 3)

    init_db()
    log_scan(
        mode=f"multi ({len(valid_results)}/{len(files)})",
        filenames=", ".join(fn or "finger.png" for fn, _ in valid_results),
        prediction=pred_bg,
        confidence=conf,
        quality_score=avg_quality,
        ridge_count=avg_ridges,
        ridge_density=avg_density,
        ridge_endings=best_res["stages"]["ridge_endings"],
        bifurcations=best_res["stages"]["bifurcations"],
        consensus=best_res["consensus"],
    )

    return {
        "prediction": pred_bg,
        "abo_group": pred_bg[:-1],
        "rh_factor": "Positive (+)" if pred_bg.endswith("+") else "Negative (-)",
        "confidence": conf,
        "low_confidence": conf < 0.60,
        "quality_score": avg_quality,
        "ridge_count": avg_ridges,
        "ridge_density": avg_density,
        "ridge_endings": best_res["stages"]["ridge_endings"],
        "bifurcations": best_res["stages"]["bifurcations"],
        "consensus": best_res["consensus"],
        "confidence_breakdown": {bg: float(p) for bg, p in zip(BLOOD_GROUPS, avg_probs.tolist())},
        "images": best_res["images"],
        "fingers_analyzed": len(valid_results),
        "fingers_total": len(files),
        "representative_finger": best_name,
        "finger_breakdown": finger_summaries,
    }


@app.get("/api/history")
def get_history():
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM scans ORDER BY id DESC LIMIT 50").fetchall()
    items = []
    for r in rows:
        item = dict(r)
        try:
            item["consensus"] = json.loads(item["consensus"])
        except Exception:
            item["consensus"] = {}
        items.append(item)
    return {"scans": items, "total": len(items)}


@app.get("/api/history/export")
def export_history_csv():
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM scans ORDER BY id DESC").fetchall()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "id", "created_at", "mode", "filenames", "prediction", "confidence",
        "quality_score", "ridge_count", "ridge_density", "ridge_endings", "bifurcations", "consensus",
    ])
    for r in rows:
        writer.writerow([
            r["id"], r["created_at"], r["mode"], r["filenames"], r["prediction"],
            r["confidence"], r["quality_score"], r["ridge_count"], r["ridge_density"],
            r["ridge_endings"], r["bifurcations"], r["consensus"],
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=haemoscan_history.csv"},
    )


@app.delete("/api/history")
def clear_history():
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM scans")
        conn.commit()
    return {"status": "cleared"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
