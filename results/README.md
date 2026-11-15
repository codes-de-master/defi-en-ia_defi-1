# Première exécution sur les données du cours

Ce dossier conserve les sorties légères des trois entraînements réalisés sur la petite base : ResNet18, EfficientNetV2-S et ConvNeXt Tiny V1. Le modèle ConvNeXt a été sélectionné selon la perte de validation, puis évalué sur le test externe fourni.

- `comparison.csv` : métriques comparatives ; le test n'a été évalué que pour le modèle retenu.
- `selection.json` : critère de sélection et candidats.
- `manifest-small.json` : découpage avec labels, groupes et hashes ; chemins de données relatifs à la racine du projet.
- `audit-small/` et `audit-four-bases/` : audits et planches d'exemples.
- Dossiers des modèles : configurations, courbes, logs et résultats de validation.
- `convnext_tiny-small-01/test/` : métriques, prédictions et matrice de confusion du test.
- `convnext_tiny-small-01/xai/` : douze cartes Grad-CAM et leur index.
- `convnext_tiny-small-01/submission.csv` : 400 prédictions au format du challenge, sans soumission en ligne.
- `video/` : métriques, prédictions par frame et aperçus des trois vidéos fournies, traitées sur GPU Apple. Les MP4 annotés complets restent locaux dans `runs/video-mps/`.
- `vlm/` : trois descriptions Qwen3-VL complètes sur Colab T4, sorties initiales conservées séparément, environnement, runner et grilles d'analyse visuelle assistée. Voir [`rapport/VLM.md`](../rapport/VLM.md).

Les analyses figurent dans [`rapport/RESULTATS.md`](../rapport/RESULTATS.md) et [`rapport/ANALYSE_XAI.md`](../rapport/ANALYSE_XAI.md). Le dossier `runs/`, les checkpoints, les poids, les archives des bases et l'environnement virtuel restent locaux et sont ignorés par Git. Les métriques de ce dossier sont un instantané ; de nouveaux entraînements écriront leurs sorties dans `runs/`.

Pour réutiliser ce manifeste après téléchargement des données, passer `--manifest results/manifest-small.json` aux commandes d'entraînement. Les racines supposées sont `data/raw/small/small` et `data/raw/test/test` ; elles peuvent être adaptées avec `--train-root` et `--test-root`.

## Étude finale du 15 novembre 2026

`experiments-20261115/` contient les résultats des onze entraînements, la validation commune, les sélections, le test des cinq architectures, douze cartes Grad-CAM et le CSV final de 400 lignes. `video-final-convnextv2/` contient les prédictions et mesures des trois vidéos du modèle final. Voir `rapport/COMPARAISONS.md`, `rapport/VIDEO_FINAL.md`, `rapport/XAI_FINAL.md` et le rapport Word rempli. Les descriptions Qwen sont dans `vlm/`.

Les poids ont été rechargés et leur intégrité vérifiée ; ils restent dans le paquet local de remise, hors Git. Le CSV Kaggle est volontairement conservé sans envoi à la demande de l’étudiant.
