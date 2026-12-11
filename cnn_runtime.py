"""
Lightweight pure-NumPy inference & Grad-CAM runtime for the trained HaemoScan CNN.
Allows cloud deployment (e.g., Render Free Tier 512 MB RAM) without installing
full TensorFlow (~1.5 GB / ~500 MB RAM) while producing identical predictions.
"""

import os
import cv2
import numpy as np

WEIGHTS_PATH = "static/cnn_weights.npz"


def export_keras_to_npz(keras_path: str = "static/blood_group_model.keras", out_path: str = WEIGHTS_PATH):
    import tensorflow as tf

    model = tf.keras.models.load_model(keras_path)
    arrays = {}
    layer_names = [
        "conv2d", "layer_normalization",
        "conv2d_1", "layer_normalization_1",
        "conv2d_2", "layer_normalization_2",
        "last_conv", "layer_normalization_3",
        "dense", "dense_1",
    ]
    for name in layer_names:
        weights = model.get_layer(name).get_weights()
        for idx, w in enumerate(weights):
            arrays[f"{name}_{idx}"] = w.astype(np.float32)

    np.savez_compressed(out_path, **arrays)
    return out_path


def _conv2d_same(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Same-padded 3x3 Conv2D on (H, W, C_in) -> (H, W, C_out)."""
    h, w, c_in = x.shape
    padded = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="constant")
    # Extract 3x3 patches -> (H, W, 3, 3, C_in)
    patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))
    # sliding_window_view places window axes at the end: (H, W, C_in, 3, 3)
    patches = patches.transpose(0, 1, 3, 4, 2).reshape(h * w, 9 * c_in)
    k_flat = kernel.reshape(9 * c_in, kernel.shape[-1])
    out = patches @ k_flat + bias
    return out.reshape(h, w, kernel.shape[-1])


def _layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Keras LayerNormalization default axis=-1, epsilon=1e-3."""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta


def _max_pool2x2(x: np.ndarray) -> np.ndarray:
    h, w, c = x.shape
    return x.reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))


class NumpyCNNModel:
    def __init__(self, weights_path: str = WEIGHTS_PATH):
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"CNN weights file not found: {weights_path}")
        self.w = np.load(weights_path)

    def forward_with_cam(self, img_input: np.ndarray, class_idx: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        img_input: shape (1, 128, 128, 1) float32 in [0, 1].
        Returns (probs (8,), cam (16, 16) normalized in [0, 1]).
        """
        x = img_input[0].astype(np.float32)

        for conv_name, ln_name in [
            ("conv2d", "layer_normalization"),
            ("conv2d_1", "layer_normalization_1"),
            ("conv2d_2", "layer_normalization_2"),
        ]:
            x = _conv2d_same(x, self.w[f"{conv_name}_0"], self.w[f"{conv_name}_1"])
            x = _layer_norm(x, self.w[f"{ln_name}_0"], self.w[f"{ln_name}_1"])
            x = np.maximum(x, 0.0)
            x = _max_pool2x2(x)

        # Last conv block (no maxpool)
        x = _conv2d_same(x, self.w["last_conv_0"], self.w["last_conv_1"])
        conv_out = x  # (16, 16, 128) - matches Keras 'last_conv' output before LN/ReLU
        x = _layer_norm(x, self.w["layer_normalization_3_0"], self.w["layer_normalization_3_1"])
        relu_out = np.maximum(x, 0.0)

        gap = np.mean(relu_out, axis=(0, 1))  # (128,)
        h1_pre = gap @ self.w["dense_0"] + self.w["dense_1"]
        h1 = np.maximum(h1_pre, 0.0)
        logits = h1 @ self.w["dense_1_0"] + self.w["dense_1_1"]

        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)

        target = int(np.argmax(probs)) if class_idx is None else int(class_idx)
        # Grad-CAM w.r.t. relu_out (pooled importance weights per channel)
        d_h1 = self.w["dense_1_0"][:, target] * (h1_pre > 0).astype(np.float32)
        d_gap = self.w["dense_0"] @ d_h1  # (128,)
        cam = np.maximum(np.tensordot(relu_out, d_gap, axes=([2], [0])), 0.0)
        if np.max(cam) > 1e-8:
            cam = cam / np.max(cam)

        return probs, cam

    def predict_probs(self, img_input: np.ndarray) -> np.ndarray:
        probs, _ = self.forward_with_cam(img_input)
        return probs


def overlay_cam(img_gray: np.ndarray, cam_16x16: np.ndarray) -> np.ndarray:
    cam_resized = cv2.resize(cam_16x16.astype(np.float32), (img_gray.shape[1], img_gray.shape[0]))
    heatmap = np.uint8(255 * np.clip(cam_resized, 0.0, 1.0))
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    img_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(img_bgr, 0.58, heatmap_color, 0.42, 0)
