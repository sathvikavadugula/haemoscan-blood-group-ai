import argparse
import glob
import json
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models

from cnn_runtime import export_keras_to_npz
from preprocess import extract_classical_features, preprocess_image_pipeline

np.random.seed(42)
tf.random.set_seed(42)

METADATA_PATH = "dataset/metadata.csv"
MODEL_PATH = "static/blood_group_model.keras"
RF_PATH = "static/rf_model.joblib"
SVM_PATH = "static/svm_model.joblib"
METRICS_PATH = "static/metrics_report.json"
EDA_PATH = "static/eda_summary.json"
BLOOD_GROUPS = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
CLASS_MAP = {bg: idx for idx, bg in enumerate(BLOOD_GROUPS)}


def load_data(data_dir: str | None = None):
    """
    Loads images from either a folder-per-class directory (e.g. data_dir/A+/*.png)
    or the default dataset/metadata.csv.
    Returns (X_img, X_feat, y, df).
    """
    if data_dir:
        rows = []
        for bg in BLOOD_GROUPS:
            folder = os.path.join(data_dir, bg)
            if not os.path.isdir(folder):
                continue
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif"):
                for path in sorted(glob.glob(os.path.join(folder, ext))):
                    rows.append({
                        "image_path": path,
                        "blood_group": bg,
                        "pattern_type": "real_sample",
                        "ridge_count": 0,
                        "gender": "Unknown",
                        "age": 0,
                    })
        if not rows:
            raise ValueError(f"No labeled images found under {data_dir}/<BLOOD_GROUP>/")
        df = pd.DataFrame(rows)
    else:
        df = pd.read_csv(METADATA_PATH)

    X_img = []
    X_feat = []
    y_list = []

    for idx, row in df.iterrows():
        stages = preprocess_image_pipeline(row["image_path"])
        img = stages["enhanced"].astype(np.float32) / 255.0
        X_img.append(np.expand_dims(img, axis=-1))
        X_feat.append(extract_classical_features(stages))
        y_list.append(CLASS_MAP[row["blood_group"]])

        if data_dir:
            df.at[idx, "ridge_count"] = int(X_feat[-1][-4])

    return (
        np.array(X_img, dtype=np.float32),
        np.array(X_feat, dtype=np.float32),
        np.array(y_list, dtype=np.int32),
        df,
    )


def generate_eda(df: pd.DataFrame):
    os.makedirs("static/images", exist_ok=True)
    sns.set_theme(style="darkgrid")
    plt.rcParams.update({
        "figure.facecolor": "#111827",
        "axes.facecolor": "#1e293b",
        "text.color": "#f8fafc",
        "axes.labelcolor": "#f8fafc",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#334155",
    })

    # 1. Blood group counts
    plt.figure(figsize=(8, 4.5))
    sns.countplot(x="blood_group", data=df, order=BLOOD_GROUPS, hue="blood_group", palette="viridis", legend=False)
    plt.title("Blood Group Distribution Across Dataset", fontsize=13, pad=10)
    plt.xlabel("Blood Group")
    plt.ylabel("Sample Count")
    plt.tight_layout()
    plt.savefig("static/images/eda_blood_group_dist.png", dpi=140, facecolor="#111827")
    plt.close()

    # 2. Fingerprint pattern vs blood group
    pivot = df.groupby(["blood_group", "pattern_type"]).size().unstack(fill_value=0).reindex(BLOOD_GROUPS)
    ax = pivot.plot(
        kind="bar",
        stacked=True,
        figsize=(9, 5),
        color=["#10b981", "#8b5cf6", "#3b82f6", "#ef4444"],
        edgecolor="none",
    )
    ax.figure.set_facecolor("#111827")
    ax.set_facecolor("#1e293b")
    plt.title("Fingerprint Pattern Composition by Blood Group", fontsize=13, pad=10)
    plt.xlabel("Blood Group")
    plt.ylabel("Samples")
    plt.xticks(rotation=0)
    plt.legend(title="Pattern", facecolor="#1e293b", edgecolor="none", labelcolor="#f8fafc")
    plt.tight_layout()
    plt.savefig("static/images/eda_pattern_by_blood_group.png", dpi=140, facecolor="#111827")
    plt.close()

    # 3. Ridge count by Rh factor
    df_copy = df.copy()
    df_copy["Rh_Factor"] = df_copy["blood_group"].apply(lambda x: "Rh Positive (+)" if x.endswith("+") else "Rh Negative (-)")
    plt.figure(figsize=(8, 4.5))
    sns.boxplot(x="Rh_Factor", y="ridge_count", data=df_copy, hue="Rh_Factor", palette=["#ef4444", "#3b82f6"], legend=False)
    plt.title("Ridge Count Distribution by Rh Factor", fontsize=13, pad=10)
    plt.xlabel("Rh Factor")
    plt.ylabel("Ridge Count")
    plt.tight_layout()
    plt.savefig("static/images/eda_ridge_count_by_rh.png", dpi=140, facecolor="#111827")
    plt.close()

    # 4. Age & gender demographics
    plt.figure(figsize=(8, 4.5))
    sns.histplot(data=df, x="age", hue="gender", multiple="stack", bins=12, palette=["#3b82f6", "#ec4899"])
    plt.title("Subject Age & Gender Distribution", fontsize=13, pad=10)
    plt.xlabel("Age")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("static/images/eda_demographics.png", dpi=140, facecolor="#111827")
    plt.close()

    summary = {
        "total_samples": int(len(df)),
        "num_classes": len(BLOOD_GROUPS),
        "blood_group_counts": {bg: int((df["blood_group"] == bg).sum()) for bg in BLOOD_GROUPS},
        "pattern_counts": {pat: int(cnt) for pat, cnt in df["pattern_type"].value_counts().items()},
        "rh_positive_mean_ridges": round(float(df_copy[df_copy["Rh_Factor"] == "Rh Positive (+)"]["ridge_count"].mean()), 2),
        "rh_negative_mean_ridges": round(float(df_copy[df_copy["Rh_Factor"] == "Rh Negative (-)"]["ridge_count"].mean()), 2),
        "age_range": [int(df["age"].min()), int(df["age"].max())],
        "gender_counts": {g: int(cnt) for g, cnt in df["gender"].value_counts().items()},
    }
    with open(EDA_PATH, "w") as f:
        json.dump(summary, f, indent=2)


def build_cnn() -> tf.keras.Model:
    inputs = layers.Input(shape=(128, 128, 1))

    x = layers.Conv2D(24, (3, 3), padding="same", kernel_initializer="he_normal")(inputs)
    x = layers.LayerNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(48, (3, 3), padding="same", kernel_initializer="he_normal")(x)
    x = layers.LayerNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(96, (3, 3), padding="same", kernel_initializer="he_normal")(x)
    x = layers.LayerNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), padding="same", kernel_initializer="he_normal", name="last_conv")(x)
    x = layers.LayerNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(len(BLOOD_GROUPS), activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.5e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def evaluate_probs(name: str, y_test: np.ndarray, y_probs: np.ndarray) -> dict:
    y_pred = np.argmax(y_probs, axis=1)
    y_test_bin = label_binarize(y_test, classes=list(range(len(BLOOD_GROUPS))))
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "macro_roc_auc": float(roc_auc_score(y_test_bin, y_probs, average="macro", multi_class="ovr")),
        "weighted_roc_auc": float(roc_auc_score(y_test_bin, y_probs, average="weighted", multi_class="ovr")),
    }


def train_and_evaluate(data_dir: str | None = None):
    os.makedirs("static/images", exist_ok=True)
    print("Loading & preprocessing dataset (images + Gabor/FFT/minutiae features)...")
    X_img, X_feat, y, df = load_data(data_dir=data_dir)
    generate_eda(df)

    idx_all = np.arange(len(y))
    idx_train_full, idx_test = train_test_split(idx_all, test_size=0.20, random_state=42, stratify=y)
    idx_train, idx_val = train_test_split(idx_train_full, test_size=0.15, random_state=42, stratify=y[idx_train_full])

    X_train_img, X_val_img, X_test_img = X_img[idx_train], X_img[idx_val], X_img[idx_test]
    X_train_feat, X_test_feat = X_feat[idx_train_full], X_feat[idx_test]
    y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]
    y_train_full = y[idx_train_full]

    print(f"Split -> Train: {len(idx_train)}, Val: {len(idx_val)}, Test: {len(idx_test)}")

    # 1. Custom CNN
    cnn = build_cnn()
    cb_list = [
        callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=7, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]
    history = cnn.fit(
        X_train_img,
        y_train,
        validation_data=(X_val_img, y_val),
        epochs=25,
        batch_size=32,
        callbacks=cb_list,
        verbose=1,
    )
    cnn.save(MODEL_PATH)
    export_keras_to_npz(MODEL_PATH)
    test_loss, _ = cnn.evaluate(X_test_img, y_test, verbose=0)
    cnn_probs = cnn.predict(X_test_img, verbose=0)
    cnn_pred = np.argmax(cnn_probs, axis=1)

    # 2. Random Forest on 44-dim Gabor + FFT + Minutiae features
    rf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1)
    rf.fit(X_train_feat, y_train_full)
    joblib.dump(rf, RF_PATH)
    rf_probs = rf.predict_proba(X_test_feat)

    # 3. RBF SVM on standardized features
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=3.0, probability=True, random_state=42))
    svm.fit(X_train_feat, y_train_full)
    joblib.dump(svm, SVM_PATH)
    svm_probs = svm.predict_proba(X_test_feat)

    # Benchmark table
    comparison = [
        evaluate_probs("Custom CNN (Images)", y_test, cnn_probs),
        evaluate_probs("Random Forest (Gabor+FFT)", y_test, rf_probs),
        evaluate_probs("RBF SVM (Gabor+FFT)", y_test, svm_probs),
    ]
    print("\n=== MODEL BENCHMARK (HELD-OUT TEST SET) ===")
    for row in comparison:
        print(
            f"{row['model']:28s} | Acc: {row['accuracy']:.4f} | "
            f"F1: {row['macro_f1']:.4f} | Macro AUC: {row['macro_roc_auc']:.4f}"
        )

    # Detailed CNN metrics
    report = classification_report(y_test, cnn_pred, target_names=BLOOD_GROUPS, output_dict=True)
    cm = confusion_matrix(y_test, cnn_pred)
    y_test_bin = label_binarize(y_test, classes=list(range(len(BLOOD_GROUPS))))

    # Confusion Matrix plot
    plt.figure(figsize=(7.5, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=BLOOD_GROUPS, yticklabels=BLOOD_GROUPS, cbar=False)
    plt.title("CNN Test Confusion Matrix", fontsize=13, pad=10)
    plt.xlabel("Predicted Blood Group")
    plt.ylabel("True Blood Group")
    plt.tight_layout()
    plt.savefig("static/images/metrics_confusion_matrix.png", dpi=140, facecolor="#111827")
    plt.close()

    # ROC curves
    roc_data = {}
    for i, bg in enumerate(BLOOD_GROUPS):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], cnn_probs[:, i])
        roc_auc = auc(fpr, tpr)
        indices = np.linspace(0, len(fpr) - 1, min(60, len(fpr)), dtype=int)
        roc_data[bg] = {
            "fpr": fpr[indices].tolist(),
            "tpr": tpr[indices].tolist(),
            "auc": float(roc_auc),
        }

    cnn_summary = comparison[0]
    metrics_payload = {
        "accuracy": cnn_summary["accuracy"],
        "loss": float(test_loss),
        "macro_roc_auc": cnn_summary["macro_roc_auc"],
        "weighted_roc_auc": cnn_summary["weighted_roc_auc"],
        "epochs_trained": len(history.history["accuracy"]),
        "train_samples": int(len(idx_train)),
        "val_samples": int(len(idx_val)),
        "test_samples": int(len(idx_test)),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "roc_curves": roc_data,
        "model_comparison": comparison,
        "history": {
            "accuracy": [float(v) for v in history.history["accuracy"]],
            "val_accuracy": [float(v) for v in history.history["val_accuracy"]],
            "loss": [float(v) for v in history.history["loss"]],
            "val_loss": [float(v) for v in history.history["val_loss"]],
        },
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"Saved models & metrics report to {METRICS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CNN, Random Forest, and SVM models for Blood Group Prediction.")
    parser.add_argument("--data-dir", type=str, default=None, help="Optional folder with A+/..O-/ image subfolders.")
    args = parser.parse_args()
    train_and_evaluate(data_dir=args.data_dir)
