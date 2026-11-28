# Défi 1 · Détection de feux de forêt

Théau Pauwels et Alexis Michel · UMONS 2026–2027

[Remise du binôme `v1.1-remise`](https://github.com/codes-de-master/defi-en-ia_defi-1/releases/tag/v1.1-remise)

| Livrable | Accès |
|---|---|
| Rapport | [Word](rapport/Rapport_Defi1_Theau_Pauwels.docx) · [PDF](rapport/Rapport_Defi1_Pauwels_Michel.pdf) |
| Code et procédure | [Manuel](MANUEL.md) · [Notebook Colab](notebooks/01_Defi1_Colab.ipynb) · [Code Python](firelab/) · [Scripts d’expériences](tools/) |
| Modèles et données | [Version de remise `v1.0-remise`](https://github.com/codes-de-master/defi-en-ia_defi-1/releases/tag/v1.0-remise) · [Inventaire et sources](ressources/inventaire.json) · [Empreintes des fragments](ressources/fragments.json) |
| Démonstrations | [Flammes et fumée](rapport/videos_annotees/204361-924209264_medium_annotee.mp4) · [Panache](rapport/videos_annotees/223848_medium_annotee.mp4) · [Terrain dégradé](rapport/videos_annotees/8934-215871562_medium_annotee.mp4) |
| Soumission Kaggle | [CSV de 400 prédictions](submission.csv) · [Historique des résultats publics](results/top5-search-20261128/kaggle-results.json) |

Le projet couvre la classification en `fire`, `no_fire` et `start_fire`, le traitement vidéo, Grad-CAM et l’option VLM avec Qwen3. Le meilleur CSV a atteint **98,5 % et la 5ᵉ place publique sur Kaggle le 28 novembre 2026**.

## Résultats et reproduction

- [Données et influence des bases](rapport/DONNEES.md) et [comparaison des architectures](rapport/COMPARAISONS.md).
- [Expériences complémentaires](rapport/COMPLEMENTS.md) avec Optuna, visualisations des couches intermédiaires, cadence vidéo et limites de la sélection Kaggle.
- [Grad-CAM](rapport/XAI_FINAL.md), [vidéo](rapport/VIDEO_FINAL.md) et [VLM](rapport/VLM.md).
- [Instructions d’installation et de reproduction](MANUEL.md) pour recharger les poids, vérifier les métriques et régénérer exactement le CSV.
