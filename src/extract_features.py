"""Étape 1 : vidéos -> caractéristiques HOG par frame (+ copies augmentées).

Usage (depuis la racine du projet) :
    python src/extract_features.py
    python src/extract_features.py --mode fixed          # zone fixe au lieu de MediaPipe
    python src/extract_features.py --aug 0               # sans augmentation
    python src/extract_features.py --only tiger dog      # seulement certains signes

Entrée  : data/raw/<signe>/*.mp4   (un dossier par signe, + éventuellement un dossier "zero")
Sortie  : data/processed/features/<signe>__<video>.npz
          data/debug/<signe>__<video>.jpg  (aperçu des crops : À REGARDER !)
"""
import argparse

import cv2
import numpy as np

import config
from features import (apply_gray_aug, crop_gray, hog_vector, jitter_box,
                      random_aug, resize_max_width)
from hand_cropper import HandCropper


def read_video_frames(path):
    """Lit la vidéo en la ramenant à TARGET_FPS images/s."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps > 240:
        fps = 30.0
    step = fps / config.TARGET_FPS
    frames, idx, next_take = [], 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx + 1e-9 >= next_take:
            frames.append(resize_max_width(frame))
            next_take += step
        idx += 1
    cap.release()
    return frames


def save_debug(frames, boxes, status, out_path, n_tiles=12):
    """Mosaïque de crops 64x64 (agrandis) : permet de vérifier la détection d'un coup d'œil."""
    n = len(frames)
    picks = np.linspace(0, n - 1, min(n_tiles, n)).astype(int)
    tiles = []
    for i in picks:
        if boxes[i] is None:
            tile = np.zeros((128, 128), np.uint8)
        else:
            tile = cv2.resize(crop_gray(frames[i], boxes[i]), (128, 128))
        tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        color = {"det": (0, 200, 0), "held": (0, 200, 255), "none": (0, 0, 255)}[status[i]]
        cv2.rectangle(tile, (0, 0), (127, 127), color, 3)
        cv2.putText(tile, f"{i}:{status[i]}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        tiles.append(tile)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + 6]) for r in range(0, len(tiles), 6)]
    cv2.imwrite(str(out_path), np.vstack(rows))


def process_video(path, mode, n_aug, rng):
    frames = read_video_frames(path)
    if len(frames) < config.SEQ_LEN:
        return None
    cropper = HandCropper(mode)
    boxes, status = [], []
    for f in frames:
        box, st = cropper.detect_box(f)
        boxes.append(box)
        status.append(st)
    cropper.close()

    det = np.array([s != "none" for s in status])
    copies = []
    for k in range(1 + n_aug):
        p = None if k == 0 else random_aug(rng)
        feats = np.zeros((len(frames), config.HOG_DIM), np.float32)
        for i, f in enumerate(frames):
            if boxes[i] is None:
                continue
            box = boxes[i]
            if p:
                box = jitter_box(box, f.shape[1], f.shape[0], p["dx"], p["dy"], p["scale"])
            g = crop_gray(f, box)
            if p:
                g = apply_gray_aug(g, p)
            feats[i] = hog_vector(g)
        copies.append(feats)
    return frames, boxes, status, det, np.stack(copies)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mediapipe", "fixed"], default=config.DETECTION_MODE)
    ap.add_argument("--aug", type=int, default=config.AUG_COPIES, help="copies augmentées par vidéo")
    ap.add_argument("--only", nargs="*", help="ne traiter que ces dossiers (signes)")
    ap.add_argument("--no-debug", action="store_true")
    args = ap.parse_args()

    config.FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    config.DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.SEED)

    folders = sorted(d for d in config.RAW_DIR.iterdir() if d.is_dir())
    if args.only:
        folders = [d for d in folders if d.name in args.only]
    if not folders:
        raise SystemExit(f"Aucun dossier trouvé dans {config.RAW_DIR} (attendu : data/raw/<signe>/*.mp4)")

    print(f"Mode de détection : {args.mode} | fps cible : {config.TARGET_FPS} | copies augmentées : {args.aug}")
    print(f"{'vidéo':45s} {'frames':>6s} {'main':>6s} {'tenue':>6s} {'aucune':>7s}")
    summary = {}
    for folder in folders:
        videos = sorted(p for p in folder.iterdir() if p.suffix.lower() in config.VIDEO_EXTS)
        for path in videos:
            out = process_video(path, args.mode, args.aug, rng)
            name = f"{folder.name}/{path.name}"
            if out is None:
                print(f"{name[:45]:45s}  trop courte, ignorée")
                continue
            frames, boxes, status, det, feats = out
            n = len(status)
            pct = {s: 100 * status.count(s) / n for s in ("det", "held", "none")}
            flag = "  <-- détection faible" if pct["det"] + pct["held"] < 50 else ""
            print(f"{name[:45]:45s} {n:6d} {pct['det']:5.0f}% {pct['held']:5.0f}% {pct['none']:6.0f}%{flag}")
            summary.setdefault(folder.name, []).append(pct["det"] + pct["held"])

            stem = f"{folder.name}__{path.stem}"
            np.savez_compressed(
                config.FEATURE_DIR / f"{stem}.npz",
                feats=feats,
                det=det,
                label=np.array(folder.name),
                video_id=np.array(f"{folder.name}/{path.stem}"),
            )
            if not args.no_debug:
                save_debug(frames, boxes, status, config.DEBUG_DIR / f"{stem}.jpg")

    print("\nTaux de frames avec main (det + tenue) par signe :")
    for label, vals in summary.items():
        print(f"  {label:10s} {np.mean(vals):5.0f}%  ({len(vals)} vidéo(s))")
    print(f"\nAperçus des crops : {config.DEBUG_DIR}  -> ouvre-les pour vérifier que la main est bien recadrée.")


if __name__ == "__main__":
    main()
