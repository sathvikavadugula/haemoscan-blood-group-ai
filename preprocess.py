import cv2
import numpy as np

IMAGE_SIZE = 128


def _load_grayscale(img_path_or_array) -> np.ndarray:
    """Load an image path or numpy array as a 128x128 grayscale uint8 array."""
    if isinstance(img_path_or_array, str):
        img = cv2.imread(img_path_or_array, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Could not load image from {img_path_or_array}")
    else:
        arr = img_path_or_array
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                img = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
            else:
                img = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        else:
            img = arr.copy()

    if img.shape != (IMAGE_SIZE, IMAGE_SIZE):
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return img


def gabor_enhance(enhanced: np.ndarray) -> np.ndarray:
    """
    Applies a bank of oriented 2D Gabor filters across 8 orientations
    to enhance periodic fingerprint ridge structures and bridge broken ridges.
    """
    img_f = enhanced.astype(np.float32) / 255.0
    # Invert so ridges are bright peaks for Gabor response
    inv = 1.0 - img_f
    max_resp = np.zeros_like(inv)

    for theta in np.linspace(0, np.pi, 8, endpoint=False):
        kernel = cv2.getGaborKernel(
            ksize=(11, 11),
            sigma=2.2,
            theta=float(theta),
            lambd=6.5,
            gamma=0.5,
            psi=0.0,
            ktype=cv2.CV_32F,
        )
        kernel -= kernel.mean()
        resp = cv2.filter2D(inv, cv2.CV_32F, kernel)
        max_resp = np.maximum(max_resp, resp)

    norm = cv2.normalize(max_resp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    # Invert back so ridges remain dark on bright background
    return cv2.bitwise_not(norm)


def detect_minutiae(skeletonized: np.ndarray) -> tuple[np.ndarray, int, int]:
    """
    Detects ridge endings (CN=1) and bifurcations (CN=3) on the 1-px skeleton
    using the Rutovitz Crossing Number (CN) algorithm.
    Returns (BGR overlay image, ridge_endings_count, bifurcations_count).
    """
    # Convert to binary ridge map where ridge pixels == 1
    skel_bin = (skeletonized < 128).astype(np.uint8)
    h, w = skel_bin.shape

    # Restrict detection to inner finger pad region to skip border artifacts
    margin = 16
    endings = []
    bifurcations = []

    # 8-neighbor clockwise offsets around (y, x)
    offsets = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]

    ys, xs = np.where(skel_bin[margin : h - margin, margin : w - margin] == 1)
    for ry, rx in zip(ys + margin, xs + margin):
        p = [int(skel_bin[ry + dy, rx + dx]) for dy, dx in offsets]
        cn = 0
        for i in range(8):
            cn += abs(p[i] - p[(i + 1) % 8])
        cn //= 2

        if cn == 1:
            endings.append((int(rx), int(ry)))
        elif cn == 3:
            bifurcations.append((int(rx), int(ry)))

    # Keep overlay clean by filtering closely spaced artifacts (min distance 6px)
    def _nms_points(pts, min_dist=6):
        kept = []
        for x, y in pts:
            if all((x - kx) ** 2 + (y - ky) ** 2 >= min_dist**2 for kx, ky in kept):
                kept.append((x, y))
        return kept

    endings = _nms_points(endings, min_dist=6)
    bifurcations = _nms_points(bifurcations, min_dist=7)

    overlay = cv2.cvtColor(skeletonized, cv2.COLOR_GRAY2BGR)
    for x, y in endings[:45]:
        cv2.circle(overlay, (x, y), 3, (16, 185, 129), 1)  # Green: ridge ending
    for x, y in bifurcations[:45]:
        cv2.circle(overlay, (x, y), 3, (59, 130, 246), 1)  # Blue: bifurcation

    return overlay, len(endings), len(bifurcations)


def check_fingerprint_quality(original: np.ndarray, enhanced: np.ndarray) -> dict:
    """
    Validates whether the uploaded image looks like a usable fingerprint scan
    by checking contrast, gradient edge density, and 2D FFT ridge-band periodicity.
    """
    std_val = float(np.std(original))
    if std_val < 8.0:
        return {
            "is_valid": False,
            "quality_score": round(std_val / 80.0, 2),
            "reason": "Image appears blank or has almost no contrast.",
        }

    # Gradient energy inside center region
    h, w = enhanced.shape
    core = enhanced[16 : h - 16, 16 : w - 16]
    gx = cv2.Sobel(core, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(core, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    mean_grad = float(np.mean(grad_mag))

    if mean_grad < 14.0:
        return {
            "is_valid": False,
            "quality_score": round(min(0.35, mean_grad / 50.0), 2),
            "reason": "Insufficient ridge detail detected (image too smooth or blurry).",
        }

    # 2D FFT spectral energy ratio in fingerprint ridge frequency band
    core_f = core.astype(np.float32) - np.mean(core)
    fshift = np.fft.fftshift(np.fft.fft2(core_f))
    power = np.abs(fshift) ** 2
    cy, cx = core.shape[0] // 2, core.shape[1] // 2
    yy, xx = np.ogrid[: core.shape[0], : core.shape[1]]
    dist = np.hypot(yy - cy, xx - cx)

    ridge_band = (dist >= 5.0) & (dist <= 32.0)
    total_energy = float(np.sum(power)) + 1e-8
    ridge_band_ratio = float(np.sum(power[ridge_band]) / total_energy)

    # Local gradient orientation coherence (standard biometric ridge flow metric)
    core_norm = core.astype(np.float32) / 255.0
    cgx = cv2.Sobel(core_norm, cv2.CV_32F, 1, 0, ksize=3)
    cgy = cv2.Sobel(core_norm, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(cgx * cgx, (9, 9), 2)
    jyy = cv2.GaussianBlur(cgy * cgy, (9, 9), 2)
    jxy = cv2.GaussianBlur(cgx * cgy, (9, 9), 2)
    coherence = float(np.mean(np.hypot(jxx - jyy, 2.0 * jxy) / (jxx + jyy + 1e-6)))

    if ridge_band_ratio < 0.24 or coherence < 0.45:
        return {
            "is_valid": False,
            "quality_score": round(min(ridge_band_ratio, coherence), 2),
            "reason": "Image does not exhibit coherent periodic fingerprint ridge patterns.",
        }

    quality_score = float(np.clip(0.45 * coherence + 0.55 * min(1.0, ridge_band_ratio / 0.7), 0.0, 0.99))
    return {
        "is_valid": True,
        "quality_score": round(quality_score, 3),
        "reason": "Valid fingerprint ridge structure detected.",
    }


def preprocess_image_pipeline(img_path_or_array) -> dict:
    """
    Runs the full fingerprint preprocessing pipeline:
    1. Grayscale normalization & resizing (128x128)
    2. CLAHE contrast enhancement + Gaussian denoising
    3. Gabor filter bank enhancement
    4. Adaptive Gaussian thresholding (binarization)
    5. Morphological skeletonization (1-px ridge thinning)
    6. Minutiae detection overlay (endings & bifurcations)
    """
    original = _load_grayscale(img_path_or_array)

    denoised = cv2.GaussianBlur(original, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    gabor = gabor_enhance(enhanced)

    binarized = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2,
    )

    bin_inv = cv2.bitwise_not(binarized)
    skeleton = np.zeros(bin_inv.shape, dtype=np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    temp_img = bin_inv.copy()

    for _ in range(40):
        eroded = cv2.erode(temp_img, element)
        dilated = cv2.dilate(eroded, element)
        temp = cv2.subtract(temp_img, dilated)
        skeleton = cv2.bitwise_or(skeleton, temp)
        temp_img = eroded
        if cv2.countNonZero(temp_img) == 0:
            break

    skeletonized = cv2.bitwise_not(skeleton)
    minutiae_img, endings_count, bifurcations_count = detect_minutiae(skeletonized)

    return {
        "original": original,
        "enhanced": enhanced,
        "gabor": gabor,
        "binarized": binarized,
        "skeletonized": skeletonized,
        "minutiae": minutiae_img,
        "ridge_endings": endings_count,
        "bifurcations": bifurcations_count,
    }


def estimate_ridge_metrics(binarized: np.ndarray, enhanced: np.ndarray) -> dict:
    """Extracts interpretable dermatoglyphic ridge count and density metrics."""
    h, w = binarized.shape
    cx, cy = w // 2, h // 2
    crop = binarized[cy - 36 : cy + 36, cx - 36 : cx + 36]

    row_lines = crop[[18, 36, 54], :] < 128
    col_lines = crop[:, [18, 36, 54]] < 128
    h_crossings = np.mean([np.sum(np.diff(line.astype(np.int32)) == 1) for line in row_lines])
    v_crossings = np.mean([np.sum(np.diff(line.astype(np.int32)) == 1) for line in col_lines])
    ridge_count = int(round(max(h_crossings, v_crossings)))
    ridge_density = float(np.mean(crop < 128))

    return {
        "ridge_count": ridge_count,
        "ridge_density": round(ridge_density, 3),
    }


def extract_classical_features(stages: dict) -> np.ndarray:
    """
    Extracts a rich 44-dimensional dermatoglyphic feature vector from a preprocessed fingerprint
    for Random Forest and SVM benchmarking:
    - 8-orientation Gabor energies (mean & std across core)
    - Radial 2D FFT power spectrum across 16 frequency rings (encodes ridge frequency/Rh)
    - Spatial quadrant ridge densities & central vs outer energy ratios (encodes Whorl/Loop/Arch)
    - Ridge count, density, ridge endings, bifurcations
    """
    enhanced = stages["enhanced"]
    binarized = stages["binarized"]
    h, w = enhanced.shape
    core = enhanced[16 : h - 16, 16 : w - 16].astype(np.float32) / 255.0
    inv = 1.0 - core

    feats = []

    # 1. Gabor orientation energies (8 angles x 2 stats = 16 features)
    for theta in np.linspace(0, np.pi, 8, endpoint=False):
        kernel = cv2.getGaborKernel((11, 11), 2.2, float(theta), 6.5, 0.5, 0.0, ktype=cv2.CV_32F)
        kernel -= kernel.mean()
        resp = cv2.filter2D(inv, cv2.CV_32F, kernel)
        feats.append(float(np.mean(np.abs(resp))))
        feats.append(float(np.std(resp)))

    # 2. Radial FFT power spectrum (16 rings)
    fshift = np.fft.fftshift(np.fft.fft2(core - np.mean(core)))
    power = np.abs(fshift) ** 2
    power /= float(np.sum(power)) + 1e-8
    cy, cx = core.shape[0] // 2, core.shape[1] // 2
    yy, xx = np.ogrid[: core.shape[0], : core.shape[1]]
    dist = np.hypot(yy - cy, xx - cx)
    for r_lo in range(2, 34, 2):
        mask = (dist >= r_lo) & (dist < r_lo + 2)
        feats.append(float(np.sum(power[mask])))

    # 3. Directional gradient balance in 4 quadrants (8 features)
    gx = cv2.Sobel(core, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(core, cv2.CV_32F, 0, 1, ksize=3)
    qh, qw = core.shape[0] // 2, core.shape[1] // 2
    for sy, ey in [(0, qh), (qh, core.shape[0])]:
        for sx, ex in [(0, qw), (qw, core.shape[1])]:
            qg_x = np.mean(np.abs(gx[sy:ey, sx:ex]))
            qg_y = np.mean(np.abs(gy[sy:ey, sx:ex]))
            feats.append(float(qg_x))
            feats.append(float(qg_y))

    # 4. Dermatoglyphic counts (4 features)
    rm = estimate_ridge_metrics(binarized, enhanced)
    feats.extend([
        float(rm["ridge_count"]),
        float(rm["ridge_density"]),
        float(stages["ridge_endings"]),
        float(stages["bifurcations"]),
    ])

    return np.array(feats, dtype=np.float32)
