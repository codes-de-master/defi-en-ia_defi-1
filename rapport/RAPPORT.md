# Défi 1 — Classification de feux, vidéo, explicabilité et VLM

**Théau Pauwels et Alexis Michel — travail en binôme — remise le 28 novembre 2026 sur Moodle.**

Le rapport Word rempli suivant le canevas est `Rapport_Defi1_Theau_Pauwels.docx`. Les analyses détaillées et les résultats numériques sont conservés avec le code pour permettre leur vérification.

## Résultat principal

La comparaison de ResNet18 sur les bases A–D retient A sur une validation commune de 300 images, équilibrée et séparée globalement par groupes SHA/dHash. La comparaison des cinq architectures puis trois variantes de réglage retient **ConvNeXt V2 Tiny sur A**, backbone gelé, Adam, LR 0,001, batch 16, meilleur checkpoint à l’époque 7.

| Mesure | Validation commune | Test fourni |
|---|---:|---:|
| Effectif | 300 | 226 |
| Accuracy | 95,33 % | 76,11 % |
| Macro-F1 | 95,36 % | 67,59 % |
| Perte | 0,1453 | 0,7560 |
| Rappel fire | 97,00 % | 66,67 % |
| Rappel start_fire | 97,00 % | 67,07 % |

L’écart entre validation et test limite la généralisation. Le test avait déjà été consulté pour le prototype ; les nouveaux choix sont faits sur validation, sans prétendre disposer d’une première estimation entièrement aveugle. Les 300 classes prédites de validation ont été reproduites à l’identique après rechargement local.

## Données et modèles

- [Analyse des bases et de leurs limites](DONNEES.md).
- [Protocole fixé avant les expériences](EXPERIENCES.md).
- [Comparaisons des bases, architectures et réglages](COMPARAISONS.md).
- Résultats bruts et configurations : `results/experiments-20261115/`.

VGG16, EfficientNetV2-S, ViT-B/16 et ConvNeXt V2 Tiny correspondent aux variantes du canevas ; ResNet18 constitue le cinquième modèle. Les recettes de préentraînement diffèrent et la résolution commune 224 ne correspond pas à toutes leurs recommandations officielles. Une graine unique et une recherche limitée ne permettent pas de conclure à une optimalité générale. Adam et le dropout ne font pas l’objet d’une ablation contrôlée.

## Vidéo et explicabilité

Les trois vidéos totalisent 1 483 images, toutes traitées et vérifiées à l’écriture. Le FPS global atteint 34,56, 23,84 et 18,64 sur Apple MPS ; seule la première tient sa cadence source. La première est toujours prédite fumée malgré des flammes visibles ; la troisième comporte de nombreux faux positifs de fumée aux instants examinés. [Analyse des vidéos finales](VIDEO_FINAL.md).

Douze Grad-CAM montrent deux succès et deux erreurs par classe réelle. Les contributions concernent tantôt les phénomènes attendus, tantôt le contexte, avec des erreurs malgré de fortes probabilités. [Analyse des cartes du modèle final](XAI_FINAL.md). Les cartes ne constituent pas une segmentation et ne démontrent pas de causalité.

## Option VLM

Qwen3-VL-4B-Instruct a décrit trois extraits sur Tesla T4 sans réentraînement, en FP16, avec six à huit images horodatées et un prompt fixe. Les générations durent 51,57, 22,71 et 16,20 secondes, hors chargement et prétraitement. Les phénomènes visibles sont globalement décrits, mais des détails non confirmés et des contradictions temporelles apparaissent. [Protocole et analyse VLM](VLM.md).

Les interprétations visuelles sont assistées par IA et doivent être relues par l’étudiant. Aucune annotation humaine exhaustive ni accuracy vidéo ou VLM n’est revendiquée.

## Challenge et livrables

Le CSV `results/experiments-20261115/final/submission.csv` contient 400 identifiants uniques : 143 fire, 143 no_fire, 114 start_fire. Soumission Kaggle validée le 27 novembre 2026 sous C-Pixel : score public 0,810 (81 %), rang 24 sur 24 équipes lors de la consultation. Ce classement est provisoire ; le leaderboard public utilise environ 50 % du test du challenge.

Le [manuel](../MANUEL.md) décrit installation, rechargement, image, vidéo, XAI et reproduction. Les poids et vidéos sont conservés hors Git ; le dépôt contient les configurations, manifestes, métriques, figures et leur provenance. Les originaux du cours restent inchangés dans `references/`. Le dépôt Moodle et la relecture finale restent à effectuer par l’étudiant.

Les expériences du prototype sur la petite base et ConvNeXt V1 sont conservées dans [RESULTATS.md](RESULTATS.md), [VIDEO.md](VIDEO.md) et [ANALYSE_XAI.md](ANALYSE_XAI.md), séparément de l’étude finale.

## Amélioration par ensemble

La seconde soumission, par moyenne des probabilités de ConvNeXt V2 A, ViT A et ResNet18 B/C, obtient **0,880 (88 %)** sur Kaggle, au **rang provisoire 23/24**, le 27 novembre 2026. Le premier CNN seul reste à 0,810 (rang 24/24 lors de son dépôt). La validation commune de l’ensemble atteint 98,34 % de macro-F1 (295/300 décisions correctes). Voir `rapport/ENSEMBLE.md` et `results/ensemble-20261127/`.
