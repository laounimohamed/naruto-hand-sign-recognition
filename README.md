# 🥷 Reconnaissance des signes de main de Naruto (HOG + RNN)

Projet de **Computer Vision** (Master ISI, Université Ibn Tofaïl, Kénitra) : reconnaissance en temps réel des signes de main de Naruto dans des séquences vidéo, par extraction de caractéristiques **HOG** et classification par réseau récurrent (**GRU**). Les signes reconnus peuvent ensuite être enchaînés pour **déclencher des jutsus avec effets visuels**.

> Sujet : *Reconnaissance des gestes de la main dans des séquences vidéo par extraction de caractéristiques HOG et classification RNN.*

<p align="center">
  <img src="docs/fireball.png" width="48%" alt="Katon : Goukakyuu no Jutsu (boule de feu)">
  <img src="docs/chidori.png" width="48%" alt="Chidori">
</p>
<p align="center"><em>Démo en temps réel : boule de feu (Boar → Horse → Tiger) et Chidori (Ox → Hare → Monkey).</em></p>

## Jutsus de la démo

| Jutsu | Séquence | Effet |
|---|---|---|
| Boule de feu | Boar → Horse → Tiger | flammes autour de la personne |
| Chidori | Ox → Hare → Monkey | éclairs et sphère lumineuse sur la main |
| Clonage (Kage Bunshin) | Ram → Snake → Tiger | copies de la personne (segmentation MediaPipe) |

## Chaîne de traitement

```
vidéo → rééchantillonnage 15 i/s → MediaPipe Hands (localisation des mains)
      → recadrage 64×64 en niveaux de gris → HOG (1764 valeurs / image)
      → fenêtres de 16 images → GRU → 13 classes
```

- **13 classes** : les 12 signes du zodiaque (rat, ox, tiger, hare, dragon, snake, horse, ram, monkey, bird, dog, boar) + `zero` (repos, aucune main).
- **MediaPipe** sert uniquement à localiser les mains ; la classification repose sur **HOG + RNN**.
- **HOG** : 9 orientations, cellules 8×8, blocs 2×2, normalisation L2-Hys.
- **Modèle** : `TimeDistributed(Dense 128)` → Dropout → GRU(64) → Dropout → Dense 64 → softmax.
- **Découpage train/test par vidéo** (jamais par image) pour éviter les fuites de données.
- **Référence** : un SVM (RBF) sur une seule image, pour mesurer l'apport de la dimension temporelle.

## Résultats

Jeu de données : **48 vidéos** filmées par l'auteur (12 signes × 4 vidéos), 192 fenêtres de test.

| Modèle | Précision de test |
|---|---|
| GRU (modèle retenu) | 77,6 % |
| SVM (une seule image) | 77,6 % |

Observations :
- Les signes étant surtout des **poses fixes**, le SVM sur une image est presque aussi bon que le GRU.
- Signe le plus difficile : **ram** (souvent confondu avec bird), puis dragon, ox, horse.
- Le jeu de test est petit (une vidéo ≈ 16 fenêtres) : les chiffres sont indicatifs.
- Le principal défi est la **variété des données** (vêtements, lumière, arrière-plan), pas l'architecture.

## Structure du projet

```
naruto_hand_signs/
├── src/
│   ├── config.py            # tous les paramètres
│   ├── hand_cropper.py      # détection des mains et recadrage
│   ├── features.py          # HOG, augmentation de données
│   ├── extract_features.py  # vidéos → caractéristiques (.npz)
│   ├── dataset.py           # fenêtres, découpage train/test
│   ├── train.py             # entraînement RNN + baseline SVM
│   ├── evaluate.py          # évaluation d'un modèle .keras
│   ├── realtime.py          # démo webcam / vidéo, collecte de données
│   └── jutsu_realtime.py    # démo jutsus : enchaînement de signes + effets visuels
├── data/raw/<signe>/*.mp4   # vidéos brutes (non versionnées)
├── models/                  # modèles entraînés (.keras)
├── outputs/                 # matrices de confusion, courbes
└── requirements.txt
```

## Installation

Python 3.10 ou 3.11 recommandé.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt
```

Les versions de MediaPipe ≥ 0.10.30 n'ont plus l'API `solutions` : gardez `mediapipe==0.10.21`.

## Utilisation

**1. Préparer les vidéos** : un dossier par signe dans `data/raw/` (ex. `data/raw/tiger/video1.mp4`), plus `data/raw/zero/` si besoin.

**2. Extraire les caractéristiques**

```bash
python src/extract_features.py
```

**3. Entraîner**

```bash
python src/train.py --cell gru
python src/train.py --cell gru --final  # entraînement sur toutes les vidéos
```

**4. Évaluer un modèle**

```bash
python src/evaluate.py --model models/gru_trainonly.keras
```

**5. Démo temps réel**

```bash
python src/realtime.py --model models/gru_trainonly.keras
```

**6. Collecter de nouvelles données pendant les tests** (pour agrandir le jeu de données)

```bash
python src/realtime.py --model models/gru_trainonly.keras --collect --session <nom>
```

**7. Démo jutsus** (enchaînement de signes et effets visuels)

```bash
python src/jutsu_realtime.py --model models/gru_trainonly.keras
```

Touches : `M` pour changer de mode, `R` pour réinitialiser, `1` / `2` / `3` pour lancer un effet directement, `Q` pour quitter.

## Limites et pistes d'amélioration

- Peu de vidéos par signe et une seule personne : le modèle peut mémoriser les vêtements et l'arrière-plan.
- Ajouter des vidéos avec d'autres personnes, d'autres tenues et d'autres éclairages.
- Masque de peau et recadrage plus serré pour réduire l'influence du fond.
- Tester en direct de façon quantitative (10 essais par jutsu, succès et faux déclenchements).

## Technologies

Python · OpenCV · MediaPipe · scikit-image · scikit-learn · TensorFlow/Keras · NumPy · Matplotlib

## Droits et données

Les images et jutsus de Naruto appartiennent à leurs ayants droit et sont utilisés ici à des fins pédagogiques uniquement. Les vidéos d'entraînement ne sont pas publiées dans ce dépôt.

## Auteur

**Mohamed Laouni** : Master ISI, Université Ibn Tofaïl, Kénitra
[LinkedIn](https://www.linkedin.com/in/mohamed-laouni) · [GitHub](https://github.com/laounimohamed)
