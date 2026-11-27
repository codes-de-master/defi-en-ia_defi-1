# Informations de remise du Défi 1

Informations communiquées par l’étudiant le 15 novembre 2026, actualisées lors de la consultation Moodle du 27 novembre 2026.

- Auteurs : **Théau Pauwels et Alexis Michel** ; travail en binôme.
- Le devoir Moodle est configuré pour une remise en groupe.
- Échéance affichée sur Moodle : **dimanche 29 novembre 2026 à 00 h 05** (date précédemment communiquée : 28 novembre).
- Dépôt du rapport : **Moodle**.
- Challenge : [Hands on AI UMONS 2026–2027](https://www.kaggle.com/competitions/hands-on-ai-umons-2026-2027).
- Consignes et supports : dossier du Défi 1 fourni par l'étudiant ; originaux de référence conservés dans `references/`.
- Vidéos : `204361-924209264_medium.mp4` (16,5 s, 1280×720), `8934-215871562_medium.mp4` (20,1 s, 2560×1440), `223848_medium.mp4` (15,5 s, 2560×1440).

Les copies de travail des vidéos sont dans `data/videos/`, ignoré par Git. Les sorties de classification sont écrites dans `runs/video/`. L'analyse quantitative des erreurs nécessite une annotation humaine ; les scores de confiance seuls ne donnent pas une accuracy vidéo.

## Résultat Kaggle du modèle final

Soumission Kaggle validée le 27 novembre 2026 sous C-Pixel : score public 0,810 (81 %), rang 24 sur 24 équipes lors de la consultation. Ce classement est provisoire ; le leaderboard public utilise environ 50 % du test du challenge. La sélection du modèle reste fondée sur la validation commune. Les autres architectures n’ont pas été soumises.

## Amélioration par ensemble

La seconde soumission, par moyenne des probabilités de ConvNeXt V2 A, ViT A et ResNet18 B/C, obtient **0,880 (88 %)** sur Kaggle, au **rang provisoire 23/24**, le 27 novembre 2026. Le premier CNN seul reste à 0,810 (rang 24/24 lors de son dépôt). La validation commune de l’ensemble atteint 98,34 % de macro-F1 (295/300 décisions correctes). Voir `rapport/ENSEMBLE.md` et `results/ensemble-20261127/`.
