"""Étape 3 : démo temps réel (webcam ou fichier vidéo).

Usage :
    python src/realtime.py                       # webcam 0, dernier modèle de models/
    python src/realtime.py --detect-only         # teste seulement la détection des mains (sans modèle)
    python src/realtime.py --mode fixed          # zone fixe : place tes mains dans le rectangle
    python src/realtime.py --source data/raw/tiger/clip.mp4 --out demo.mp4
    python src/realtime.py --source clip.mp4 --no-display      # affiche les prédictions dans la console

Touche  q  pour quitter.
"""
import argparse
import json
import time
from collections import deque

import cv2
import numpy as np

import config
from features import crop_gray, hog_vector, resize_max_width
from hand_cropper import HandCropper


def pick_model(path):
    if path:
        return path
    models = sorted(config.MODEL_DIR.glob("*.keras"), key=lambda p: p.stat().st_mtime)
    if not models:
        raise SystemExit("Aucun modèle dans models/ : lance d'abord  python src/train.py --final")
    return models[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="0 = webcam, ou chemin d'une vidéo")
    ap.add_argument("--model", default=None)
    ap.add_argument("--mode", choices=["mediapipe", "fixed"], default=config.DETECTION_MODE)
    ap.add_argument("--detect-only", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.6, help="confiance minimale pour afficher un signe")
    ap.add_argument("--smooth", type=int, default=5, help="nombre de prédictions moyennées")
    ap.add_argument("--flip", action="store_true", help="effet miroir")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--out", default=None, help="enregistre la vidéo annotée")
    args = ap.parse_args()

    model, classes = None, None
    if not args.detect_only:
        from tensorflow.keras.models import load_model
        model_path = pick_model(args.model)
        model = load_model(model_path)
        classes = json.loads((config.MODEL_DIR / "labels.json").read_text())
        print(f"Modèle : {model_path} | classes : {classes}")

    is_cam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source), cv2.CAP_DSHOW) if is_cam and hasattr(cv2, "CAP_DSHOW") \
        else cv2.VideoCapture(int(args.source) if is_cam else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la source : {args.source}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps != src_fps or src_fps > 240:
        src_fps = 30.0

    cropper = HandCropper(args.mode)
    feat_buf = deque(maxlen=config.SEQ_LEN)
    det_buf = deque(maxlen=config.SEQ_LEN)
    prob_hist = deque(maxlen=args.smooth)
    writer = None

    label_txt, conf = "...", 0.0
    last_status, last_box = "none", None
    idx, next_take, last_take, last_print = 0, 0.0, 0.0, None
    t_start = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = resize_max_width(frame)
        if args.flip:
            frame = cv2.flip(frame, 1)

        # ---- échantillonnage à TARGET_FPS (même logique que pour l'entraînement) ----
        if is_cam:
            now = time.time()
            take = (now - last_take) >= 1.0 / config.TARGET_FPS
            if take:
                last_take = now
        else:
            take = idx + 1e-9 >= next_take
            if take:
                next_take += src_fps / config.TARGET_FPS
        idx += 1

        if take:
            box, status = cropper.detect_box(frame)
            last_box, last_status = box, status
            if box is None:
                feat_buf.append(np.zeros(config.HOG_DIM, np.float32))
                det_buf.append(False)
            else:
                feat_buf.append(hog_vector(crop_gray(frame, box)))
                det_buf.append(True)

            if model is not None and len(feat_buf) == config.SEQ_LEN:
                frac = float(np.mean(det_buf))
                if frac == 0.0:
                    probs = np.zeros(len(classes), np.float32)
                    probs[classes.index(config.REST_CLASS)] = 1.0
                    prob_hist.append(probs)
                elif frac >= config.MIN_DET_FRACTION:
                    x = np.asarray(feat_buf, np.float32)[None]
                    prob_hist.append(model(x, training=False).numpy()[0])
                else:
                    prob_hist.clear()
                    label_txt, conf = "...", 0.0     # transition : on ne décide pas
                if prob_hist:
                    mean = np.mean(prob_hist, axis=0)
                    best = int(mean.argmax())
                    conf = float(mean[best])
                    label_txt = classes[best] if conf >= args.threshold else "?"

            if args.no_display and label_txt != last_print and model is not None:
                print(f"t={idx / src_fps:5.1f}s  {label_txt:10s} conf={conf:.2f}")
                last_print = label_txt

        # ---- affichage ----
        if last_box is not None:
            x1, y1, x2, y2 = last_box
            color = (0, 200, 0) if last_status == "det" else (0, 200, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if model is not None:
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 46), (0, 0, 0), -1)
            cv2.putText(frame, f"{label_txt}  {conf * 100:.0f}%", (10, 33),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        else:
            cv2.putText(frame, f"detection: {last_status}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        if args.out:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
            writer.write(frame)
        if not args.no_display:
            cv2.imshow("Naruto hand signs", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cropper.close()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Terminé en {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
