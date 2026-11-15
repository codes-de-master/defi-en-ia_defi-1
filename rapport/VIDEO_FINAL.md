# Application vidéo du modèle final

Les trois vidéos sont traitées par ConvNeXt V2 Tiny entraîné sur A et sélectionné sur la validation commune. Le modèle est rechargé depuis son artefact autonome ; chaque image est classifiée avec le même prétraitement 224 × 224 que l'évaluation. La résolution native et la cadence source sont conservées à l'écriture, sans saut d'image ; la sortie ne contient pas d'audio.

| Source | Images vérifiées | FPS source | FPS globaux | FPS forward seul | Cadence source tenue | Changements de classe |
|---|---:|---:|---:|---:|---|---:|
| 204361-924209264_medium | 495 | 29,97 | 34,56 | 49,74 | Oui | 0 |
| 223848_medium | 387 | 25,00 | 23,84 | 49,40 | Non | 25 |
| 8934-215871562_medium | 601 | 29,97 | 18,64 | 46,36 | Non | 30 |

Mesures sur GPU Apple MPS, après échauffement. Le FPS global inclut décodage, redimensionnement, inférence, annotation et encodage. Le forward seul exclut les autres étapes. Le coût des vidéos 2560 × 1440 explique une partie de l'écart avec la vidéo 1280 × 720, sans permettre de quantifier séparément chaque coût. Ces résultats sont ceux d'une exécution et non d'un benchmark répété. La cadence source tenue indique la capacité de traitement mesurée sur ce matériel ; aucune capture en direct n'a été testée.

## Prédictions et observations

- **204361-924209264_medium** : les 495 images sont prédites `start_fire`. Les six instants inspectés montrent un panache avec des flammes visibles à plusieurs instants. La fumée est reconnue, mais la classe `fire` n'est jamais émise malgré les flammes. Une classification exclusive à trois classes ne permet pas d'exprimer simultanément la présence de feu et de fumée.
- **223848_medium** : 67 images `fire`, 320 `start_fire`, avec 25 transitions. Les six instants inspectés montrent un panache dense et un éclairage solaire intense, sans flammes distinctes. Les prédictions `fire` demandent donc examen ; couleurs et lumière sont des explications possibles, sans preuve causale. La stabilité temporelle n'est pas garantie.
- **8934-215871562_medium** : 533 images `start_fire` et 68 `no_fire`, avec 30 transitions. Les six instants inspectés montrent un terrain dégradé et des arbres morts, mais aucune fumée ni flamme discernable. Les nombreuses prédictions `start_fire` constituent un signal de faux positifs à examiner. Les changements de point de vue peuvent contribuer aux fluctuations, sans être une cause démontrée.

Ces observations sont une analyse visuelle assistée de six instants répartis sur chaque séquence, à relire par l'étudiant. Elles ne constituent pas une annotation exhaustive des 1 483 images. Aucune accuracy, précision ou sensibilité vidéo n'est calculée sans vérité terrain temporelle indépendante. Les probabilités softmax ne sont pas des mesures de correction.

Les résultats du prototype ConvNeXt V1 sur la petite base sont conservés dans `VIDEO.md`. Le nouveau modèle améliore l'accuracy du test d'images, mais cette amélioration ne garantit pas un meilleur comportement sur chaque vidéo : la troisième séquence est désormais majoritairement prédite fumée. Ce constat justifie des données de scènes dégradées sans combustion et des exemples difficiles de nuages/lumière dans de futures études.

## Fichiers

Vidéos annotées : `runs/video-final-convnextv2/*_annotee.mp4`.

Prédictions image par image, cadences et SHA256 des sources : `results/video-final-convnextv2/`. Les planches `*_echantillons.jpg` montrent les six instants réellement inspectés avec leur prédiction.

Les liens de partage destinés à l'encadrement doivent être ajoutés lors de la préparation du dépôt Moodle. Les fichiers lourds restent disponibles localement et ne sont pas versionnés dans Git.
