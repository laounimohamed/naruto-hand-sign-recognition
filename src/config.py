"""Paramètres globaux du projet (tout se règle ici)."""
from pathlib import Path

# ---------- Dossiers ----------
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"                    # data/raw/<signe>/*.mp4
FEATURE_DIR = ROOT / "data" / "processed" / "features"
DEBUG_DIR = ROOT / "data" / "debug"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
REST_CLASS = "zero"          # classe "aucun signe" (mains au repos)

# ---------- Échantillonnage vidéo ----------
TARGET_FPS = 15              # toutes les vidéos et le temps réel sont ramenés à ~15 images/s
MAX_WIDTH = 640              # les images plus larges sont réduites (accélère tout)
SEQ_LEN = 16                 # nombre de frames par séquence (~1 s à 15 fps)
STRIDE = 4                   # décalage entre deux fenêtres (en frames)

# ---------- HOG ----------
IMG_SIZE = 64                # le crop de la main est redimensionné en 64x64
HOG_PARAMS = dict(
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
)
HOG_DIM = 1764               # 7*7 blocs * 4 cellules * 9 orientations

# ---------- Détection de la main ----------
DETECTION_MODE = "mediapipe"          # "mediapipe" ou "fixed" (zone fixe au centre)
FIXED_ROI = (0.25, 0.10, 0.50, 0.75)  # x, y, largeur, hauteur (fractions de l'image)
BBOX_MARGIN = 0.25                    # marge autour des mains détectées
HOLD_FRAMES = 5                       # garde la dernière boîte si la détection saute
MIN_DET_CONF = 0.4                    # seuil de confiance MediaPipe

# ---------- Construction des séquences ----------
MIN_DET_FRACTION = 0.8       # une fenêtre "signe" exige >= 80 % de frames avec main
AUG_COPIES = 3               # copies augmentées par vidéo (en plus de l'originale)
TEST_FRACTION = 0.25         # part des vidéos (par signe) réservée au test (min 1 si >= 2 vidéos)
SEED = 42
