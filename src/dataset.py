"""Construction des séquences (fenêtres de SEQ_LEN frames) et séparation train/test PAR VIDÉO."""
import numpy as np

import config


def load_videos():
    vids = []
    for f in sorted(config.FEATURE_DIR.glob("*.npz")):
        z = np.load(f)
        vids.append(dict(
            id=str(z["video_id"]),
            folder=str(z["label"]),
            feats=z["feats"],      # (K copies, N frames, D)
            det=z["det"],          # (N,) main présente (détectée ou tenue)
        ))
    if not vids:
        raise SystemExit("Aucune feature trouvée : lance d'abord  python src/extract_features.py")
    return vids


def class_names(vids):
    names = sorted({v["folder"] for v in vids} - {config.REST_CLASS})
    return names + [config.REST_CLASS]          # "zero" toujours en dernier


def window_index(vids, seq_len=None, stride=None):
    """Liste (num_vidéo, copie, début, label_texte).

    - dossier "zero"                       -> label zero
    - fenêtre sans aucune main détectée    -> label zero (repos, ajouté automatiquement)
    - fenêtre avec >= MIN_DET_FRACTION     -> label du dossier (le signe)
    - fenêtre intermédiaire (transition)   -> ignorée
    """
    seq_len = seq_len or config.SEQ_LEN
    stride = stride or config.STRIDE
    idx = []
    for vi, v in enumerate(vids):
        k_copies, n, _ = v["feats"].shape
        for s in range(0, n - seq_len + 1, stride):
            frac = float(v["det"][s:s + seq_len].mean())
            if v["folder"] == config.REST_CLASS or frac == 0.0:
                lab = config.REST_CLASS
            elif frac >= config.MIN_DET_FRACTION:
                lab = v["folder"]
            else:
                continue
            for k in range(k_copies):
                idx.append((vi, k, s, lab))
    return idx


def split_videos(vids, seed=None, test_fraction=None):
    """Choisit les vidéos de test, signe par signe (au moins 1 si le signe a >= 2 vidéos)."""
    rng = np.random.default_rng(config.SEED if seed is None else seed)
    test_fraction = config.TEST_FRACTION if test_fraction is None else test_fraction
    by_folder = {}
    for v in vids:
        by_folder.setdefault(v["folder"], []).append(v["id"])
    test_ids = set()
    for folder, ids in by_folder.items():
        ids = sorted(ids)
        rng.shuffle(ids)
        if len(ids) >= 2:
            n_test = max(1, int(round(len(ids) * test_fraction)))
            test_ids.update(ids[:n_test])
        else:
            print(f"[attention] '{folder}' n'a qu'une vidéo : pas de test possible pour ce signe")
    return test_ids


def materialize(vids, idx, classes, seq_len=None):
    """Construit X (n, T, D) float32, y (n,), et le numéro de vidéo de chaque fenêtre."""
    seq_len = seq_len or config.SEQ_LEN
    cls = {c: i for i, c in enumerate(classes)}
    x = np.empty((len(idx), seq_len, config.HOG_DIM), np.float32)
    y = np.empty(len(idx), np.int64)
    vid = np.empty(len(idx), np.int64)
    for j, (vi, k, s, lab) in enumerate(idx):
        x[j] = vids[vi]["feats"][k, s:s + seq_len]
        y[j] = cls[lab]
        vid[j] = vi
    return x, y, vid


def get_splits(final=False):
    """Retourne (X_train, y_train, X_test, y_test, classes).

    final=True : tout est mis dans l'entraînement (modèle de démo), test = vide.
    """
    vids = load_videos()
    classes = class_names(vids)
    idx = window_index(vids)
    test_ids = set() if final else split_videos(vids)

    train_idx = [t for t in idx if vids[t[0]]["id"] not in test_ids]
    test_idx = [t for t in idx if vids[t[0]]["id"] in test_ids and t[1] == 0]  # test : copies non augmentées

    x_tr, y_tr, _ = materialize(vids, train_idx, classes)
    if test_idx:
        x_te, y_te, _ = materialize(vids, test_idx, classes)
    else:
        x_te = np.empty((0, config.SEQ_LEN, config.HOG_DIM), np.float32)
        y_te = np.empty(0, np.int64)

    print(f"Vidéos : {len(vids)} (test : {len(test_ids)}) | classes : {len(classes)}")
    print(f"{'classe':10s} {'train':>7s} {'test':>6s}")
    for i, c in enumerate(classes):
        print(f"{c:10s} {int((y_tr == i).sum()):7d} {int((y_te == i).sum()):6d}")
    return x_tr, y_tr, x_te, y_te, classes
