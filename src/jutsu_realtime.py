"""Jutsu demo: sign recognition + sequences of seals + visual effects.

Put this file in src/ and run it from the project root:

    python src/jutsu_realtime.py --model models/rnn_trainonly.keras

Keys
    M      switch mode:  SIGNS (shows the sign you make)  <->  JUTSU (waits for a sequence of seals)
    R      reset the collected seals (JUTSU mode)
    1 2 3  play an effect directly, to test it without making seals (1 fireball, 2 chidori, 3 clone)
    Q      quit

The three jutsus (edit JUTSUS below to change the sequences; the seal names must
be class names of your model, see models/labels.json):
    1  Fireball : boar -> horse -> tiger   (short demo version of the real, longer sequence)
    2  Chidori  : ox -> hare -> monkey
    3  Clone    : ram -> snake -> tiger

Effects (all drawn with OpenCV / NumPy):
    Fireball  glowing ball + particles above your hands
    Chidori   jagged lightning bolts with a glow around your hands
    Clone     MediaPipe selfie segmentation cuts you out, copies are pasted next to you,
              with smoke puffs when they appear and disappear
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

FONT = cv2.FONT_HERSHEY_SIMPLEX
DURATION = 4.0                     # seconds an effect lasts

# Order = number keys 1, 2, 3
JUTSUS = {
    "fireball": dict(name="Katon: Goukakyuu no Jutsu!", seals=["boar", "horse", "tiger"]),
    "chidori": dict(name="Chidori!", seals=["ox", "hare", "monkey"]),
    "clone": dict(name="Bunshin no Jutsu!", seals=["ram", "snake", "tiger"]),
}

# (horizontal shift as a fraction of the image width, scale). Outer copies first.
CLONE_LAYOUT = [(-0.40, 0.80), (0.40, 0.80), (-0.22, 0.92), (0.22, 0.92)]


# ----------------------------------------------------------------------
# Small drawing helpers
# ----------------------------------------------------------------------
def put_text(frame, text, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(frame, text, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def lerp(a, b, k):
    return tuple(int(a[i] + (b[i] - a[i]) * k) for i in range(3))


def fire_color(r):
    """r = 0 (just born, bright yellow) -> 1 (about to die, dark red). BGR."""
    if r < 0.4:
        return lerp((150, 255, 255), (0, 170, 255), r / 0.4)
    return lerp((0, 170, 255), (0, 30, 180), min(1.0, (r - 0.4) / 0.6))


def draw_banner(frame, text):
    h, w = frame.shape[:2]
    scale = 1.0
    (tw, _), _ = cv2.getTextSize(text, FONT, scale, 2)
    if tw > w - 20:
        scale = (w - 20) / tw
        (tw, _), _ = cv2.getTextSize(text, FONT, scale, 2)
    put_text(frame, text, ((w - tw) // 2, int(h * 0.93)), scale, (0, 255, 255), 2)


# ----------------------------------------------------------------------
# Sequence matcher
# ----------------------------------------------------------------------
class SequenceMatcher:
    """Turns the stream of recognized signs into a list of seals, and spots jutsus.

    A seal is accepted when the same sign has been recognized `hold` updates in a row
    (about hold / 15 seconds). The same seal twice in a row needs a "release" in between
    (hands down or an uncertain answer). The list resets after `timeout` seconds
    without a new seal.
    """
    REST = {"zero", "?", "..."}

    def __init__(self, jutsus, hold=6, timeout=4.0):
        self.jutsus, self.hold, self.timeout = jutsus, hold, timeout
        self.reset()

    def reset(self):
        self.seals, self.cand, self.count = [], None, 0
        self.released, self.t_last = True, 0.0

    def update(self, label, now):
        """Returns the key of a completed jutsu, or None."""
        if self.seals and now - self.t_last > self.timeout:
            self.seals = []
        if label in self.REST:
            self.released, self.cand, self.count = True, None, 0
            return None
        if label == self.cand:
            self.count += 1
        else:
            self.cand, self.count = label, 1
        if self.count == self.hold and (not self.seals or label != self.seals[-1] or self.released):
            self.seals.append(label)
            self.t_last, self.released = now, False
            for key, j in self.jutsus.items():
                s = j["seals"]
                if len(self.seals) >= len(s) and self.seals[-len(s):] == s:
                    self.seals = []
                    return key
        return None


# ----------------------------------------------------------------------
# Effects
# ----------------------------------------------------------------------
class Effects:
    def __init__(self):
        self.key = None
        self.seg = None                      # MediaPipe segmentation, created on first clone
        self.rng = np.random.default_rng()

    @property
    def active(self):
        return self.key is not None

    def start(self, key, now, shape):
        h, w = shape[:2]
        self.key, self.t0, self.last = key, now, now
        self.center = (w // 2, h // 2)
        self.size = int(0.3 * min(h, w))
        self.p = np.zeros((0, 6), np.float32)      # particles: x, y, vx, vy, age, life
        self.puffs = [(self.rng.uniform(-1, 1), self.rng.uniform(-1, 1), self.rng.uniform(0.5, 1.0))
                      for _ in range(12)]

    def draw(self, frame, box, now):
        if self.key is None:
            return frame
        t = now - self.t0
        if t >= DURATION:
            self.key = None
            return frame
        dt = min(0.1, now - self.last)
        self.last = now
        h, w = frame.shape[:2]
        if box is not None:                          # follow the hands
            x1, y1, x2, y2 = box
            self.center = ((x1 + x2) // 2, (y1 + y2) // 2)
            self.size = int(np.clip(x2 - x1, 70, 0.6 * min(h, w)))
        fade = float(np.clip((DURATION - t) / 0.6, 0.0, 1.0))

        if self.key == "fireball":
            frame = self._fireball(frame, t, dt, fade)
        elif self.key == "chidori":
            frame = self._chidori(frame, fade)
        elif self.key == "clone":
            frame = self._clone(frame, t)
        draw_banner(frame, JUTSUS[self.key]["name"])
        return frame

    # ---------------- fireball ----------------
    def _fireball(self, frame, t, dt, fade):
        cx, cy = self.center
        size = self.size
        ball_r = int(size * (0.25 + 0.5 * min(1.0, t / 1.5)))      # the ball grows
        by = int(cy - size * 0.2)
        n = 12
        ang = self.rng.uniform(0, 2 * np.pi, n)
        rad = ball_r * np.sqrt(self.rng.uniform(0, 1, n))
        new = np.zeros((n, 6), np.float32)
        new[:, 0] = cx + rad * np.cos(ang)
        new[:, 1] = by + rad * np.sin(ang)
        new[:, 2] = self.rng.normal(0, 30, n)
        new[:, 3] = -self.rng.uniform(40, 200, n)                  # flames go up
        new[:, 5] = self.rng.uniform(0.4, 0.9, n)
        self.p = np.vstack([self.p, new])
        self.p[:, 0] += self.p[:, 2] * dt
        self.p[:, 1] += self.p[:, 3] * dt
        self.p[:, 4] += dt
        self.p = self.p[self.p[:, 4] < self.p[:, 5]]

        overlay = np.zeros_like(frame)
        cv2.circle(overlay, (cx, by), ball_r, (0, 70, 200), -1)
        cv2.circle(overlay, (cx, by), int(ball_r * 0.55), (30, 140, 230), -1)
        for x, y, _, _, age, life in self.p:
            r = age / life
            rr = max(2, int(ball_r * 0.22 * (1 - 0.7 * r)))
            cv2.circle(overlay, (int(x), int(y)), rr, fire_color(r), -1)
        overlay = cv2.GaussianBlur(overlay, (0, 0), max(3, ball_r * 0.15))
        overlay = cv2.convertScaleAbs(overlay, alpha=0.5 * fade)
        return cv2.add(frame, overlay)                              # additive = glow

    # ---------------- chidori ----------------
    def _chidori(self, frame, fade):
        cx, cy = self.center
        size = self.size
        glow = np.zeros_like(frame)
        core = np.zeros_like(frame)
        for _ in range(12):
            ang = self.rng.uniform(0, 2 * np.pi)
            length = size * self.rng.uniform(0.7, 1.7)
            pts = []
            for i in range(9):
                r = length * i / 8
                jit = size * 0.07 if i > 0 else 0.0
                x = cx + r * np.cos(ang) + self.rng.normal(0, jit)
                y = cy + r * np.sin(ang) + self.rng.normal(0, jit)
                pts.append((int(x), int(y)))
            pts = np.array(pts, np.int32).reshape(-1, 1, 2)
            cv2.polylines(glow, [pts], False, (255, 140, 30), 6, cv2.LINE_AA)
            cv2.polylines(core, [pts], False, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(glow, (cx, cy), int(size * 0.35), (255, 150, 40), -1)
        cv2.circle(core, (cx, cy), int(size * 0.18), (255, 255, 255), -1)
        glow = cv2.GaussianBlur(glow, (0, 0), 6)
        fx = cv2.convertScaleAbs(cv2.add(glow, core), alpha=fade)
        dark = cv2.convertScaleAbs(frame, alpha=1.0 - 0.15 * fade)   # a bit darker, so the light pops
        return cv2.add(dark, fx)

    # ---------------- clone ----------------
    def _smoke(self, frame, centers, phase, size):
        """One 'poof' at each center. phase 0 -> 1 = puff grows and fades."""
        if phase <= 0.0 or phase >= 1.0:
            return frame
        overlay = frame.copy()
        for cx, cy in centers:
            for ox, oy, rr in self.puffs:
                r = int(size * (0.25 + 0.55 * phase) * rr)
                px = int(cx + ox * size * phase * 1.2)
                py = int(cy + oy * size * phase * 1.2)
                cv2.circle(overlay, (px, py), max(2, r), (225, 225, 225), -1)
        alpha = 0.9 * (1.0 - phase) ** 0.7
        return cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)

    def _clone(self, frame, t):
        h, w = frame.shape[:2]
        if self.seg is None:
            import mediapipe as mp
            self.seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
        res = self.seg.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mask = res.segmentation_mask
        if mask is None:
            return frame
        a = np.clip((cv2.GaussianBlur(mask.astype(np.float32), (7, 7), 0) - 0.35) / 0.3, 0.0, 1.0)

        ys, xs = np.nonzero(a > 0.5)
        cx0, cy0 = (float(xs.mean()), float(ys.mean())) if len(xs) else (w / 2, h / 2)

        # clones appear after the first puff and vanish in the last one
        clone_alpha = float(np.clip((t - 0.25) / 0.15, 0, 1) * np.clip((DURATION - 0.6 - t) / 0.15, 0, 1))
        frame_f = frame.astype(np.float32)
        out = frame_f.copy()
        if clone_alpha > 0:
            for dx_frac, sc in CLONE_LAYOUT:
                M = np.float32([[sc, 0, w / 2 * (1 - sc) + dx_frac * w],
                                [0, sc, h * (1 - sc)]])               # scale around the bottom center
                img_c = cv2.warpAffine(frame_f, M, (w, h))
                a_c = cv2.warpAffine(a, M, (w, h))
                ac = (a_c * clone_alpha)[..., None]
                out = out * (1 - ac) + img_c * ac
            a3 = a[..., None]
            out = out * (1 - a3) + frame_f * a3                       # the real you stays on top
        result = np.clip(out, 0, 255).astype(np.uint8)

        centers = [(cx0 + dx * w, cy0) for dx, _ in CLONE_LAYOUT]
        puff = int(min(h, w) * 0.22)
        result = self._smoke(result, centers, t / 0.8, puff)                          # appear
        result = self._smoke(result, centers, (t - (DURATION - 0.9)) / 0.9, puff)    # disappear
        return result


# ----------------------------------------------------------------------
# Main loop (same recognition logic as realtime.py)
# ----------------------------------------------------------------------
def pick_model(path):
    if path:
        return path
    models = sorted(config.MODEL_DIR.glob("*.keras"), key=lambda p: p.stat().st_mtime)
    if not models:
        raise SystemExit("No model in models/ : run  python src/train.py --final  first")
    return models[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index (1 = external webcam) or a video path")
    ap.add_argument("--model", default=None)
    ap.add_argument("--mode", choices=["mediapipe", "fixed"], default=config.DETECTION_MODE)
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--hold", type=int, default=6, help="updates a sign must stay stable to count as a seal")
    ap.add_argument("--timeout", type=float, default=4.0, help="seconds allowed between two seals")
    ap.add_argument("--flip", action="store_true", help="mirror the image")
    ap.add_argument("--out", default=None, help="save the annotated video")
    args = ap.parse_args()

    from tensorflow.keras.models import load_model
    model_path = pick_model(args.model)
    model = load_model(model_path)
    classes = json.loads((config.MODEL_DIR / "labels.json").read_text())
    print(f"Model: {model_path} | classes: {classes}")
    for key, j in JUTSUS.items():
        bad = [s for s in j["seals"] if s not in classes]
        if bad:
            raise SystemExit(f"Jutsu '{key}' uses seals the model does not know: {bad}\nClasses: {classes}")

    is_cam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source), cv2.CAP_DSHOW) if is_cam else cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open the source: {args.source}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps != src_fps or src_fps > 240:
        src_fps = 30.0

    cropper = HandCropper(args.mode)
    matcher = SequenceMatcher(JUTSUS, hold=args.hold, timeout=args.timeout)
    fx = Effects()
    feat_buf = deque(maxlen=config.SEQ_LEN)
    det_buf = deque(maxlen=config.SEQ_LEN)
    prob_hist = deque(maxlen=args.smooth)
    writer = None

    mode = "signs"
    label_txt, conf = "...", 0.0
    last_box, last_status = None, "none"
    idx, next_take, last_take = 0, 0.0, 0.0
    jutsu_keys = list(JUTSUS.keys())

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = resize_max_width(frame)
        if args.flip:
            frame = cv2.flip(frame, 1)
        now = time.time()

        # ---- sample at TARGET_FPS (same logic as training) ----
        if is_cam:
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

            if len(feat_buf) == config.SEQ_LEN:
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
                    label_txt, conf = "...", 0.0
                if prob_hist:
                    mean = np.mean(prob_hist, axis=0)
                    best = int(mean.argmax())
                    conf = float(mean[best])
                    label_txt = classes[best] if conf >= args.threshold else "?"

            if mode == "jutsu" and not fx.active:
                fired = matcher.update(label_txt, now)
                if fired:
                    fx.start(fired, now, frame.shape)

        # ---- effects, hand box, HUD ----
        if fx.active:
            frame = fx.draw(frame, last_box, now)
            if not fx.active:
                matcher.reset()
        elif last_box is not None:
            x1, y1, x2, y2 = last_box
            color = (0, 200, 0) if last_status == "det" else (0, 200, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 52), (0, 0, 0), -1)
        if mode == "signs":
            put_text(frame, f"{label_txt}  {conf * 100:.0f}%", (10, 36), 1.0, (255, 255, 255), 2)
            put_text(frame, "[SIGNS mode]", (w - 150, 20), 0.5, (0, 255, 255))
            put_text(frame, "M = jutsu mode | 1 2 3 = test effects | Q = quit", (10, h - 12), 0.45)
        else:
            seq = "  >  ".join(s.upper() for s in matcher.seals) or "waiting for a sequence..."
            put_text(frame, seq, (10, 36), 0.8, (255, 255, 255), 2)
            put_text(frame, "[JUTSU mode]", (w - 150, 20), 0.5, (0, 255, 255))
            put_text(frame, f"now: {label_txt}", (w - 150, 44), 0.5, (0, 255, 0))
            for i, key in enumerate(jutsu_keys):
                j = JUTSUS[key]
                put_text(frame, f"{i + 1}. {key}: " + " > ".join(j["seals"]),
                         (10, h - 12 - 18 * (len(jutsu_keys) - 1 - i)), 0.45)

        if args.out:
            if writer is None:
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
            writer.write(frame)
        cv2.imshow("Jutsu demo", frame)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("m"):
            mode = "jutsu" if mode == "signs" else "signs"
            matcher.reset()
        elif k == ord("r"):
            matcher.reset()
        elif k in (ord("1"), ord("2"), ord("3")):
            fx.start(jutsu_keys[k - ord("1")], now, frame.shape)

    cap.release()
    cropper.close()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
