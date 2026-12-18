"""Prétraitement d'une frame -> vecteur HOG, et petites augmentations."""
import cv2
import numpy as np
from skimage.feature import hog

import config


def resize_max_width(frame):
    h, w = frame.shape[:2]
    if w <= config.MAX_WIDTH:
        return frame
    scale = config.MAX_WIDTH / w
    return cv2.resize(frame, (config.MAX_WIDTH, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def crop_gray(frame_bgr, box):
    """Recadre la boîte, passe en niveaux de gris et redimensionne en IMG_SIZE x IMG_SIZE."""
    x1, y1, x2, y2 = box
    roi = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (config.IMG_SIZE, config.IMG_SIZE), interpolation=cv2.INTER_AREA)


def hog_vector(gray):
    """Descripteur HOG d'un crop 64x64 -> vecteur de 1764 valeurs."""
    return hog(gray, **config.HOG_PARAMS).astype(np.float32)


# ----------------------------------------------------------------------
# Augmentation (une même transformation pour toutes les frames d'une copie,
# afin que la séquence reste cohérente dans le temps)
# ----------------------------------------------------------------------
def random_aug(rng):
    return dict(
        dx=rng.uniform(-0.08, 0.08),
        dy=rng.uniform(-0.08, 0.08),
        scale=rng.uniform(0.9, 1.15),
        angle=rng.uniform(-10, 10),
        alpha=rng.uniform(0.75, 1.25),   # contraste
        beta=rng.uniform(-25, 25),       # luminosité
        blur=bool(rng.random() < 0.3),
    )


def jitter_box(box, w, h, dx, dy, scale):
    x1, y1, x2, y2 = box
    s = x2 - x1
    cx = (x1 + x2) / 2 + dx * s
    cy = (y1 + y2) / 2 + dy * s
    side = int(max(16, min(s * scale, min(w, h))))
    nx = int(round(cx - side / 2))
    ny = int(round(cy - side / 2))
    nx = max(0, min(nx, w - side))
    ny = max(0, min(ny, h - side))
    return (nx, ny, nx + side, ny + side)


def apply_gray_aug(gray, p):
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), p["angle"], 1.0)
    out = cv2.warpAffine(gray, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    out = cv2.convertScaleAbs(out, alpha=p["alpha"], beta=p["beta"])
    if p["blur"]:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out
