import csv
import os
import random
import cv2
import numpy as np

BLOOD_GROUPS = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
GENDERS = ["Male", "Female"]
IMAGE_SIZE = 128
SAMPLES_PER_CLASS = 120  # 960 images total for clean train/val/test generalization


def generate_fingerprint_image(pattern_type: str, ridge_count: int, seed: int | None = None) -> np.ndarray:
    """
    Synthesizes a 128x128 grayscale fingerprint image with realistic ridge structures:
    - whorl: concentric spiral ridges
    - loop: parabolic U-shaped ridges
    - arch: smooth wave-like ridges
    - composite: twin-loop S-shaped / double-core ridges
    """
    rng = np.random.default_rng(seed)

    x = np.linspace(-1.15, 1.15, IMAGE_SIZE)
    y = np.linspace(-1.15, 1.15, IMAGE_SIZE)
    X, Y = np.meshgrid(x, y)

    # Slight natural finger placement shift & rotation
    cx = float(rng.uniform(-0.12, 0.12))
    cy = float(rng.uniform(-0.12, 0.12))
    angle = float(rng.uniform(-0.22, 0.22))
    cos_a, sin_a = np.cos(angle), np.sin(angle)

    Xr = (X - cx) * cos_a - (Y - cy) * sin_a
    Yr = (X - cx) * sin_a + (Y - cy) * cos_a

    # Mild organic elastic warp
    dx = 0.05 * np.sin(2.0 * np.pi * Yr * 0.75 + rng.uniform(0, 2 * np.pi))
    dy = 0.05 * np.sin(2.0 * np.pi * Xr * 0.75 + rng.uniform(0, 2 * np.pi))
    Xd = Xr + dx
    Yd = Yr + dy

    # Ridge spatial frequency directly encodes ridge density (Rh+ vs Rh-)
    freq = 4.5 + (ridge_count / 24.0) * 10.5

    if pattern_type == "whorl":
        r = np.sqrt(Xd**2 + Yd**2)
        theta = np.arctan2(Yd, Xd)
        phase = 2.0 * np.pi * freq * r + 1.0 * theta
    elif pattern_type == "loop":
        r = np.sqrt(Xd**2 + (Yd - 0.15) ** 2)
        phase = 2.0 * np.pi * freq * (r + (Yd - 0.15))
    elif pattern_type == "arch":
        arch_curve = 0.48 * np.exp(-2.8 * Xd**2)
        phase = 2.0 * np.pi * freq * (Yd - arch_curve)
    else:  # composite (double loop / twin core)
        r1 = np.sqrt((Xd - 0.25) ** 2 + (Yd - 0.15) ** 2)
        r2 = np.sqrt((Xd + 0.25) ** 2 + (Yd + 0.15) ** 2)
        phase = 2.0 * np.pi * freq * 0.55 * (r1 - r2) + 1.5 * np.arctan2(Yd, Xd)

    # Add realistic minutiae dislocations (ridge endings / bifurcations)
    num_minutiae = int(rng.integers(2, 5))
    for _ in range(num_minutiae):
        mx = float(rng.uniform(-0.65, 0.65))
        my = float(rng.uniform(-0.65, 0.65))
        if np.hypot(mx, my) > 0.25:  # Keep core recognizable
            phase += 0.35 * np.arctan2(Yd - my, Xd - mx)

    ridges = ((np.cos(phase) + 1.0) * 0.5 * 255.0).astype(np.float32)

    # Scanner sensor noise & blur
    noise = rng.normal(0, 12.0, ridges.shape).astype(np.float32)
    ridges_noisy = np.clip(ridges + noise, 0, 255).astype(np.uint8)
    ridges_blur = cv2.GaussianBlur(ridges_noisy, (3, 3), 0)
    _, ridges_thresh = cv2.threshold(ridges_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fingerprint = cv2.addWeighted(ridges_blur, 0.35, ridges_thresh, 0.65, 0)

    # Oval finger-pad vignette mask
    mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    cv2.ellipse(
        mask,
        (IMAGE_SIZE // 2, IMAGE_SIZE // 2),
        (int(IMAGE_SIZE * 0.44), int(IMAGE_SIZE * 0.50)),
        0,
        0,
        360,
        255,
        -1,
    )
    mask_blur = cv2.GaussianBlur(mask, (17, 17), 0).astype(np.float32) / 255.0
    final_img = fingerprint.astype(np.float32) * mask_blur + 245.0 * (1.0 - mask_blur)

    grain = rng.normal(0, 3.0, final_img.shape).astype(np.float32)
    return np.clip(final_img + grain, 0, 255).astype(np.uint8)


def main():
    os.makedirs("dataset/images", exist_ok=True)
    os.makedirs("static/samples", exist_ok=True)

    random.seed(42)
    np.random.seed(42)

    # Dermatoglyphic pattern mapping (with slight natural variation)
    abo_primary_pattern = {
        "A": ("whorl", ["loop", "composite"]),
        "B": ("arch", ["loop", "whorl"]),
        "O": ("loop", ["whorl", "arch"]),
        "AB": ("composite", ["whorl", "loop"]),
    }

    metadata = []
    idx = 1

    for bg in BLOOD_GROUPS:
        abo = bg[:-1]
        is_rh_pos = bg.endswith("+")
        primary, secondary = abo_primary_pattern[abo]

        for _ in range(SAMPLES_PER_CLASS):
            # 94% follow primary pattern, 6% natural dermatoglyphic variation
            if random.random() < 0.94:
                pattern = primary
            else:
                pattern = random.choice(secondary)

            # Rh+ tends to have higher ridge density; Rh- lower ridge density
            if is_rh_pos:
                ridge_count = int(np.clip(np.random.normal(19.0, 1.5), 15, 25))
            else:
                ridge_count = int(np.clip(np.random.normal(10.5, 1.5), 6, 14))

            gender = random.choice(GENDERS)
            age = random.randint(18, 65)

            img = generate_fingerprint_image(pattern, ridge_count, seed=idx + 1000)
            rel_path = f"dataset/images/fp_{idx:04d}.png"
            cv2.imwrite(rel_path, img)

            metadata.append({
                "image_path": rel_path,
                "blood_group": bg,
                "pattern_type": pattern,
                "ridge_count": ridge_count,
                "gender": gender,
                "age": age,
            })
            idx += 1

    csv_path = "dataset/metadata.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_path", "blood_group", "pattern_type", "ridge_count", "gender", "age"],
        )
        writer.writeheader()
        writer.writerows(metadata)

    # Create clean sample templates for one-click testing in the web UI
    ui_samples = [
        ("sample_A_pos.png", "whorl", 20, 101),
        ("sample_A_neg.png", "whorl", 10, 102),
        ("sample_B_pos.png", "arch", 19, 103),
        ("sample_B_neg.png", "arch", 10, 104),
        ("sample_AB_pos.png", "composite", 20, 105),
        ("sample_AB_neg.png", "composite", 10, 106),
        ("sample_O_pos.png", "loop", 19, 107),
        ("sample_O_neg.png", "loop", 10, 108),
    ]
    for fname, pat, rc, s in ui_samples:
        img = generate_fingerprint_image(pat, rc, seed=s)
        cv2.imwrite(f"static/samples/{fname}", img)

    print(f"Generated {len(metadata)} fingerprint images in dataset/images and 8 UI samples in static/samples.")


if __name__ == "__main__":
    main()
