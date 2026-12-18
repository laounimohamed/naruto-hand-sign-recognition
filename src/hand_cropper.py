"""Localisation des mains : renvoie une boîte carrée à recadrer.

Deux modes :
- "mediapipe" : MediaPipe Hands sert UNIQUEMENT à localiser les mains
  (boîte englobant toutes les mains détectées). La reconnaissance reste HOG + RNN.
- "fixed"     : zone fixe au centre de l'image (l'utilisateur place ses mains dedans).
"""
import cv2

import config


class HandCropper:
    def __init__(self, mode=None):
        self.mode = mode or config.DETECTION_MODE
        self._hands = None
        self._last_box = None
        self._missed = 0
        if self.mode == "mediapipe":
            import mediapipe as mp  # import tardif : inutile en mode "fixed"

            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=1,
                min_detection_confidence=config.MIN_DET_CONF,
                min_tracking_confidence=config.MIN_DET_CONF,
            )

    # ------------------------------------------------------------------
    def detect_box(self, frame_bgr):
        """Retourne (box, status).

        box    : (x1, y1, x2, y2) carré en pixels, ou None
        status : "det" (main détectée), "held" (ancienne boîte conservée), "none"
        """
        h, w = frame_bgr.shape[:2]

        if self.mode == "fixed":
            fx, fy, fw, fh = config.FIXED_ROI
            box = self._square((fx * w, fy * h, (fx + fw) * w, (fy + fh) * h), w, h, margin=0.0)
            return box, "det"

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._hands.process(rgb)
        if res.multi_hand_landmarks:
            xs, ys = [], []
            for hand in res.multi_hand_landmarks:
                for lm in hand.landmark:
                    xs.append(lm.x * w)
                    ys.append(lm.y * h)
            box = self._square((min(xs), min(ys), max(xs), max(ys)), w, h)
            self._last_box = box
            self._missed = 0
            return box, "det"

        # pas de détection : on garde la dernière boîte pendant quelques frames
        self._missed += 1
        if self._last_box is not None and self._missed <= config.HOLD_FRAMES:
            return self._last_box, "held"
        return None, "none"

    # ------------------------------------------------------------------
    @staticmethod
    def _square(box, w, h, margin=None):
        """Agrandit la boîte (marge), la rend carrée et la ramène dans l'image."""
        margin = config.BBOX_MARGIN if margin is None else margin
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
        side = int(max(48, min(side, min(w, h))))
        sx = int(round(cx - side / 2))
        sy = int(round(cy - side / 2))
        sx = max(0, min(sx, w - side))
        sy = max(0, min(sy, h - side))
        return (sx, sy, sx + side, sy + side)

    def close(self):
        if self._hands is not None:
            self._hands.close()
            self._hands = None
