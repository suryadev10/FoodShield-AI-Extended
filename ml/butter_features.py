"""
Butter-specific image preprocessing and feature extraction.

Independent of every other FoodShield AI detector. Nothing here is shared with
or imported by the milk, turmeric, black pepper, red chilli or cinnamon models.

Why hand-crafted features for butter?
    Butter adulteration (vanaspati / hydrogenated fat, margarine, starch,
    artificial colour, excess moisture) mainly changes colour tone, gloss,
    surface texture and grain. These properties are captured directly by
    colour statistics, specular-highlight ratios and texture descriptors,
    without depending on an ImageNet backbone tuned for spice powders.

Feature vector (FEATURE_VERSION below) - all computed on a central ROI:
    * LAB and HSV colour moments (mean, std, skew per channel)   -> 18
    * Normalised LAB a*/b* and HSV hue histograms (16 bins each) -> 48
    * Gloss / specular highlight ratios                          -> 3
    * Gradient (Sobel) magnitude statistics                      -> 4
    * Laplacian variance (sharpness / surface grain)             -> 1
    * Uniform LBP histogram (10 bins, radius 1, 8 neighbours)    -> 10
    * Grey-level co-occurrence statistics (contrast, homogeneity,
      energy, correlation) at 0 and 90 degrees                   -> 8
    ------------------------------------------------------------------
    Total                                                          92
"""
from pathlib import Path

import cv2
import numpy as np

FEATURE_VERSION = "butter-handcrafted-v1"
FEATURE_LENGTH = 92
WORKING_SIZE = 384          # resize longest side before ROI crop
ROI_FRACTION = 0.70         # central crop to reduce plate/background influence
GLCM_LEVELS = 32


def load_and_preprocess(image_path):
    """Read an image, normalise size and return the central BGR ROI."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    h, w = image.shape[:2]
    scale = WORKING_SIZE / float(max(h, w))
    if scale != 1.0:
        image = cv2.resize(
            image,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    h, w = image.shape[:2]
    ch, cw = int(h * ROI_FRACTION), int(w * ROI_FRACTION)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    roi = image[y0:y0 + ch, x0:x0 + cw]

    # Mild denoise that preserves edges/texture (butter grain is subtle).
    roi = cv2.bilateralFilter(roi, d=5, sigmaColor=30, sigmaSpace=5)
    return roi


def _moments(channel):
    values = channel.astype(np.float64).ravel()
    mean = values.mean()
    std = values.std()
    skew = 0.0 if std < 1e-9 else float(np.mean(((values - mean) / std) ** 3))
    return [mean, std, skew]


def _norm_hist(channel, bins, value_range):
    hist, _ = np.histogram(channel.ravel(), bins=bins, range=value_range)
    total = hist.sum()
    return (hist / total).tolist() if total else [0.0] * bins


def _uniform_lbp_hist(gray):
    """Rotation-invariant uniform LBP (P=8, R=1) histogram, 10 bins."""
    g = gray.astype(np.int16)
    center = g[1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    bits = np.stack(
        [(g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx] >= center)
         for dy, dx in offsets],
        axis=0,
    ).astype(np.uint8)

    transitions = np.sum(bits != np.roll(bits, 1, axis=0), axis=0)
    ones = bits.sum(axis=0)
    codes = np.where(transitions <= 2, ones, 9)  # 0..8 uniform, 9 = non-uniform
    hist = np.bincount(codes.ravel(), minlength=10).astype(np.float64)
    return (hist / hist.sum()).tolist()


def _glcm_stats(gray, dx, dy):
    q = (gray.astype(np.int32) * GLCM_LEVELS // 256).clip(0, GLCM_LEVELS - 1)
    h, w = q.shape
    a = q[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    b = q[max(0, dy):h - max(0, -dy) if dy < 0 else h, max(0, dx):w if dx >= 0 else w + dx]
    b = b[:a.shape[0], :a.shape[1]]

    glcm = np.zeros((GLCM_LEVELS, GLCM_LEVELS), dtype=np.float64)
    np.add.at(glcm, (a.ravel(), b.ravel()), 1)
    glcm = glcm + glcm.T
    glcm /= glcm.sum()

    i, j = np.indices(glcm.shape)
    contrast = float(np.sum(glcm * (i - j) ** 2))
    homogeneity = float(np.sum(glcm / (1.0 + np.abs(i - j))))
    energy = float(np.sqrt(np.sum(glcm ** 2)))
    mu_i, mu_j = np.sum(i * glcm), np.sum(j * glcm)
    sd_i = np.sqrt(np.sum(glcm * (i - mu_i) ** 2))
    sd_j = np.sqrt(np.sum(glcm * (j - mu_j) ** 2))
    correlation = 0.0 if sd_i * sd_j < 1e-9 else float(
        np.sum(glcm * (i - mu_i) * (j - mu_j)) / (sd_i * sd_j)
    )
    return [contrast, homogeneity, energy, correlation]


def extract_features_from_roi(roi):
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    features = []

    # Colour moments
    for c in range(3):
        features.extend(_moments(lab[:, :, c]))
    for c in range(3):
        features.extend(_moments(hsv[:, :, c]))

    # Colour distribution histograms (yellowness / tint are key for butter)
    features.extend(_norm_hist(lab[:, :, 1], 16, (0, 256)))
    features.extend(_norm_hist(lab[:, :, 2], 16, (0, 256)))
    features.extend(_norm_hist(hsv[:, :, 0], 16, (0, 180)))

    # Gloss / specular highlights (fat crystal structure affects sheen)
    v = hsv[:, :, 2].astype(np.float64)
    s = hsv[:, :, 1].astype(np.float64)
    features.append(float(np.mean((v > 235) & (s < 40))))
    features.append(float(np.mean(v > 200)))
    features.append(float(np.percentile(v, 98) - np.percentile(v, 50)))

    # Gradient statistics
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    features.extend([float(mag.mean()), float(mag.std()),
                     float(np.percentile(mag, 90)), float(np.mean(mag > 40))])

    # Sharpness / grain
    features.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

    # Micro-texture
    features.extend(_uniform_lbp_hist(gray))

    # Co-occurrence texture (horizontal and vertical neighbours)
    features.extend(_glcm_stats(gray, 1, 0))
    features.extend(_glcm_stats(gray, 0, 1))

    vector = np.asarray(features, dtype=np.float64)
    if vector.shape[0] != FEATURE_LENGTH:
        raise RuntimeError(
            f"Butter feature length mismatch: {vector.shape[0]} != {FEATURE_LENGTH}"
        )
    if not np.isfinite(vector).all():
        raise ValueError("Butter feature extraction produced invalid values.")
    return vector


def extract_features(image_path):
    """Full butter pipeline: load -> preprocess -> 92-dim feature vector."""
    return extract_features_from_roi(load_and_preprocess(Path(image_path)))
