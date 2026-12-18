"""Étape 2 : entraînement du RNN (GRU / LSTM / SimpleRNN) sur les séquences HOG + baseline SVM.

Usage :
    python src/train.py                      # train/test par vidéo, rapport + matrice de confusion
    python src/train.py --cell lstm          # comparer GRU / LSTM / rnn
    python src/train.py --final              # entraîne sur TOUT (modèle pour la démo temps réel)

Sorties : models/<cell>_trainonly.keras (ou _final), models/labels.json, outputs/*.png
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight

import config
from dataset import get_splits


def build_model(num_classes, cell="gru"):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    rnn = {"gru": layers.GRU, "lstm": layers.LSTM, "rnn": layers.SimpleRNN}[cell]
    inp = layers.Input(shape=(config.SEQ_LEN, config.HOG_DIM))
    x = layers.TimeDistributed(layers.Dense(128, activation="relu"))(inp)   # réduit 1764 -> 128 par frame
    x = layers.Dropout(0.3)(x)
    x = rnn(64)(x)                                                            # lit la séquence
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_confusion(cm, classes, path, title):
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(title)
    thr = cm.max() / 2 if cm.max() else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_history(hist, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, name in zip(axes, ("loss", "accuracy"), ("Perte", "Accuracy")):
        ax.plot(hist.history[key], label="train")
        if f"val_{key}" in hist.history:
            ax.plot(hist.history[f"val_{key}"], label="test")
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=["gru", "lstm", "rnn"], default="gru")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--final", action="store_true", help="entraîner sur toutes les vidéos (pas de test)")
    ap.add_argument("--no-baseline", action="store_true")
    args = ap.parse_args()

    import tensorflow as tf
    tf.keras.utils.set_random_seed(config.SEED)

    config.MODEL_DIR.mkdir(exist_ok=True)
    config.OUTPUT_DIR.mkdir(exist_ok=True)

    x_tr, y_tr, x_te, y_te, classes = get_splits(final=args.final)
    has_test = len(x_te) > 0

    # poids de classes (la classe "zero" est souvent plus fréquente)
    present = np.unique(y_tr)
    w = compute_class_weight("balanced", classes=present, y=y_tr)
    class_weight = {int(c): float(v) for c, v in zip(present, w)}

    model = build_model(len(classes), args.cell)
    model.summary()
    hist = model.fit(
        x_tr, y_tr,
        epochs=args.epochs,
        batch_size=args.batch,
        validation_data=(x_te, y_te) if has_test else None,
        class_weight=class_weight,
        shuffle=True,
        verbose=2,
    )

    tag = "final" if args.final else "trainonly"
    model_path = config.MODEL_DIR / f"{args.cell}_{tag}.keras"
    model.save(model_path)
    (config.MODEL_DIR / "labels.json").write_text(json.dumps(classes, ensure_ascii=False))
    plot_history(hist, config.OUTPUT_DIR / f"courbes_{args.cell}_{tag}.png")
    print(f"\nModèle sauvegardé : {model_path}")

    if not has_test:
        print("Mode --final : pas d'évaluation (tout est dans l'entraînement).")
        return

    # ---------- évaluation du RNN ----------
    labels_all = list(range(len(classes)))
    pred = model.predict(x_te, verbose=0).argmax(1)
    acc = accuracy_score(y_te, pred)
    print(f"\n=== {args.cell.upper()} : accuracy test = {acc:.3f} ({len(y_te)} séquences) ===")
    print(classification_report(y_te, pred, labels=labels_all, target_names=classes, zero_division=0))
    cm = confusion_matrix(y_te, pred, labels=labels_all)
    plot_confusion(cm, classes, config.OUTPUT_DIR / f"confusion_{args.cell}.png",
                   f"{args.cell.upper()} - accuracy {acc:.2f}")

    # ---------- baseline : SVM sur le HOG d'UNE seule frame (milieu de la fenêtre) ----------
    if not args.no_baseline:
        mid = config.SEQ_LEN // 2
        svm = SVC(kernel="rbf", C=10, gamma="scale")
        svm.fit(x_tr[:, mid, :], y_tr)
        pred_svm = svm.predict(x_te[:, mid, :])
        acc_svm = accuracy_score(y_te, pred_svm)
        print(f"=== Baseline SVM (1 frame) : accuracy test = {acc_svm:.3f} ===")
        cm2 = confusion_matrix(y_te, pred_svm, labels=labels_all)
        plot_confusion(cm2, classes, config.OUTPUT_DIR / "confusion_svm.png", f"SVM - accuracy {acc_svm:.2f}")
        print(f"\nComparaison  {args.cell.upper()} : {acc:.3f}   |   SVM : {acc_svm:.3f}")


if __name__ == "__main__":
    main()
