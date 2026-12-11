# Ball detection with OpenCV

[English](#english) | [Français](#français)

![Detection result](docs/images/detection_single.png)

## English

School project, September to October 2025 (4th year of engineering school, MEA).

Detection of yellow balls in still images, videos and a live webcam stream with Python and OpenCV, based on colour segmentation in HSV space.

### Approach

1. **Colour space**: RGB depends heavily on lighting, so the image is converted to HSV, where the hue (H) can be isolated from brightness (V) and saturation (S).
2. **Thresholding**: a binary mask keeps the pixels in the yellow range. Thresholds can be tuned live with trackbars; the values kept are H 15 to 50, S 150 to 255 (100 for video), V 212 to 255.
3. **Cleaning**: morphological opening removes noise, closing fills small holes.
4. **Detection**: `findContours` extracts the yellow regions, and `minEnclosingCircle` gives the centre and radius of each ball, drawn in red and green on the image.
5. **Video and webcam**: the same pipeline is applied frame by frame with `cv2.VideoCapture`, with a 1 ms wait for real-time processing on the webcam.

![Pipeline: image, mask, cleaned mask, detection](docs/images/pipeline.png)

### Results

- Reliable detection of isolated yellow balls on varied images, videos (including a billiards video) and the live webcam stream.
- Morphological cleaning removes most false positives from the raw mask.
- Limits: several touching balls are merged into a single region, and the result still depends on lighting and colour balance. Separating touching balls (for example with a distance transform and watershed, or a Hough circle step) would be the next improvement.

| Several balls | Video |
|---|---|
| ![Multiple balls](docs/images/detection_multi.png) | ![Video](docs/images/detection_video.png) |

The full report (in French) is in [docs/rapport-projet.pdf](docs/rapport-projet.pdf).

### Running it

```
pip install -r requirements.txt
cd src
python detect_image.py ../data/balle_6.jpg
python detect_video.py path/to/video.mp4
python detect_webcam.py
```

Press `Esc` to quit. Test images are in `data/`.

Tools: Python, OpenCV, NumPy.

---

## Français

Projet d'école, septembre à octobre 2025 (4e année d'école d'ingénieur, MEA).

Détection de balles jaunes sur des images, des vidéos et en direct à la webcam avec Python et OpenCV, par segmentation de couleur dans l'espace HSV.

### Démarche

1. **Espace colorimétrique** : le RGB dépend fortement de la luminosité, l'image est donc convertie en HSV, où la teinte (H) peut être isolée de l'intensité (V) et de la saturation (S).
2. **Seuillage** : un masque binaire garde les pixels dans la plage du jaune. Les seuils sont réglables en direct avec des trackbars ; les valeurs retenues sont H de 15 à 50, S de 150 à 255 (100 en vidéo), V de 212 à 255.
3. **Nettoyage** : une ouverture morphologique supprime le bruit, une fermeture comble les petits trous.
4. **Détection** : `findContours` extrait les zones jaunes et `minEnclosingCircle` donne le centre et le rayon de chaque balle.
5. **Vidéo et webcam** : le même traitement est appliqué image par image avec `cv2.VideoCapture`, avec une attente de 1 ms pour la webcam afin de rester en temps réel.

### Résultats

- Détection fiable des balles jaunes isolées sur des images variées, des vidéos (dont une partie de billard) et en direct à la webcam.
- Le nettoyage morphologique supprime la plupart des faux positifs du masque brut.
- Limites : plusieurs balles collées sont fusionnées en une seule zone, et le résultat dépend encore de l'éclairage. La séparation des balles collées serait la prochaine amélioration.

Le rapport complet est disponible dans [docs/rapport-projet.pdf](docs/rapport-projet.pdf).

Outils : Python, OpenCV, NumPy.
