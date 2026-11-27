# Résultats effectivement obtenus

Ces résultats proviennent des fichiers d'audit et des runs terminés. Les parties sans sortie restent à réaliser.

## Audit des bases

| Base | Feu | Pas de feu | Fumée | Illisibles |
|---|---:|---:|---:|---:|
| A | 500 | 500 | 500 | 0 |
| B | 500 | 500 | 500 | 0 |
| C | 500 | 500 | 500 | 0 |
| D | 80 | 1380 | 40 | 0 |
| test | 18 | 126 | 82 | 0 |

Les bases A, B et C sont équilibrées en effectifs. La base D contient 92 % d'images sans feu : un classifieur constant « no_fire » y obtiendrait 92 % d'accuracy sans détecter de feu ni de fumée. Cette observation impose d'examiner les rappels par classe et les changements de distribution.

### Images exactement communes

Chevauchements de SHA-256 uniques ; cela ne compte pas toutes les images visuellement proches.

| Bases | Images identiques |
|---|---:|
| A / B | 23 |
| A / C | 47 |
| A / D | 27 |
| A / test | 0 |
| B / C | 1000 |
| B / D | 422 |
| B / test | 0 |
| C / D | 460 |
| C / test | 0 |
| D / test | 0 |

Groupes de similarités dHash/SHA : 1773. Hashes portant des labels contradictoires entre bases : 0.
Les groupes dHash doivent être examinés visuellement. La balance des classes ne suffit pas à établir la qualité des annotations ou l'indépendance des scènes.

## Découpage de la petite base

Identifiant : `3ff7e70094129a99ffb4c7c9678c8868430fa752fcf4cc4fa74431c1d38b3712`.

| Ensemble | Feu | Pas de feu | Fumée | Total |
|---|---:|---:|---:|---:|
| train | 26 | 26 | 26 | 78 |
| val | 7 | 6 | 7 | 20 |
| test | 18 | 126 | 82 | 226 |

Images d'entraînement exclues pour proximité avec le test : 2.
Les groupes vidéo d'origine ne sont pas disponibles : l'absence de fuite entre séquences n'est pas démontrée.

## Première comparaison sur la petite base

Backbones ImageNet gelés ; seules les têtes sont entraînées. Même manifeste, graine, optimiseur et budget maximal de dix époques. Les temps proviennent de CPU locaux ; les deux modèles de comparaison ont pu s'exécuter simultanément, donc les durées d'entraînement ne sont pas un benchmark contrôlé.

| Architecture | Validation loss | Validation accuracy | Modèle MB | Entraînement s |
|---|---:|---:|---:|---:|
| convnext_tiny | 0.2124 | 100.0% | 106.2 | 113.4 |
| efficientnet_v2_s | 0.5048 | 90.0% | 77.8 | 154.3 |
| resnet18 | 0.5065 | 90.0% | 42.7 | 25.2 |

La validation comporte seulement vingt images. Ce premier essai sert de référence et ne remplace pas l'étude des bases ni des hyperparamètres. ConvNeXt Tiny implémenté dans ce prototype est V1. La comparaison complémentaire des variantes du canevas est présentée dans COMPARAISONS.md.

## Test final du modèle convnext_tiny

Accuracy : 72.12% sur 226 images. Perte : 0.6169.

| Classe | Précision | Rappel | F1 | Effectif |
|---|---:|---:|---:|---:|
| fire | 30.00% | 66.67% | 41.38% | 18 |
| no_fire | 83.96% | 70.63% | 76.72% | 126 |
| start_fire | 77.50% | 75.61% | 76.54% | 82 |

Le test est consulté après la sélection sur validation. Aucun réglage supplémentaire ne doit être justifié par ce résultat.

Cartes Grad-CAM produites : 12, dont 0 cartes nulles. Voir `ANALYSE_XAI.md` pour une première lecture qualitative.

Fichier de soumission généré : 400 lignes, 400 identifiants uniques. Répartition prédite : {'start_fire': 112, 'fire': 156, 'no_fire': 132}. Aucun envoi en ligne réalisé.

## Classification des vidéos fournies

Modèle ConvNeXt Tiny V1 déjà sélectionné ; toutes les images sont traitées sur GPU Apple (MPS), sans saut de frame. Les cadences incluent lecture, prétraitement, annotation et écriture, après échauffement.

| Vidéo | Images | FPS source | FPS traitement | Cadence source tenue |
|---|---:|---:|---:|---|
| 204361-924209264_medium.mp4 | 495 | 29.97 | 50.33 | Oui |
| 223848_medium.mp4 | 387 | 25.00 | 30.59 | Oui |
| 8934-215871562_medium.mp4 | 601 | 29.97 | 21.21 | Non |

Ces mesures portent sur la vitesse de traitement. Elles ne mesurent pas l'accuracy vidéo : une annotation humaine des séquences est nécessaire. Voir `VIDEO.md` pour les observations qualitatives et les distributions de prédictions.

## Descriptions Qwen3-VL sur Colab

Trois extraits ont été décrits sur Tesla T4, sans réentraînement, en FP16 avec un plafond de 768 nouveaux tokens. Les sorties se terminent naturellement avant ce plafond. Les images ont été examinées dans une analyse visuelle assistée, à relire par l'étudiant.

| Extrait | Images échantillonnées | Tokens générés | Génération s |
|---|---:|---:|---:|
| 204361-924209264_medium_extrait.mp4 | 6 | 465 | 51.57 |
| 223848_medium_extrait.mp4 | 8 | 224 | 22.71 |
| 8934-215871562_medium_extrait.mp4 | 6 | 163 | 16.20 |

Voir `VLM.md` pour le protocole et les limites : détails non confirmés, analyse temporelle fragile et absence d'évaluation statistique sur seulement trois extraits. Les durées excluent chargement, prétraitement et écriture.

## Étude complémentaire exécutée

Les comparaisons sur A–D, les quatre variantes du canevas et les réglages sont terminés. Voir COMPARAISONS.md, XAI_FINAL.md et VIDEO_FINAL.md pour le modèle final ConvNeXt V2. Les résultats précédents restent ceux du prototype.

## Parties restant à valider

- Relecture par l’étudiant du rapport et des interprétations assistées.
- Soumission Kaggle validée le 27 novembre 2026 sous C-Pixel : score public 0,810 (81 %), rang 24 sur 24 équipes lors de la consultation. Ce classement est provisoire ; le leaderboard public utilise environ 50 % du test du challenge.
- Finalisation de l'analyse des erreurs vidéo et annotation humaine pour toute métrique quantitative.
- Relecture par l'étudiant de l'analyse qualitative des descriptions VLM ; extension éventuelle des exemples.
- Finalisation du rapport de Théau Pauwels et Alexis Michel et des liens de remise, à déposer sur Moodle pour le 28 novembre 2026.
