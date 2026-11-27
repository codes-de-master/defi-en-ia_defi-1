# Ensemble pour le challenge Kaggle

Après la première soumission (ConvNeXt V2 seul, score public 0,810), six moyennes de probabilités ont été comparées sur les mêmes 300 images de validation. Aucun nouvel entraînement ni annotation du test du challenge n’a été utilisé.

| Membres à poids égaux | Accuracy validation | Macro-F1 validation | Perte |
|---|---:|---:|---:|
| convnextv2_tiny-A + vit_b_16-A + resnet18-B + resnet18-C | 98.33% | 98.3366% | 0.1711 |
| convnextv2_tiny-A + convnextv2_tiny-lr-high + convnextv2_tiny-finetune + vit_b_16-A | 96.67% | 96.6795% | 0.1255 |
| convnextv2_tiny-A + vit_b_16-A + resnet18-A | 96.67% | 96.6632% | 0.1419 |
| convnextv2_tiny-A + vit_b_16-A | 96.00% | 95.9893% | 0.1253 |
| convnextv2_tiny-A + convnextv2_tiny-lr-high + vit_b_16-A | 95.00% | 95.0154% | 0.1271 |
| convnextv2_tiny-A + vit_b_16-A + vgg16-A | 94.67% | 94.6711% | 0.1442 |

L’ensemble retenu combine ConvNeXt V2 Tiny sur A, ViT-B/16 sur A et ResNet18 sur B et C. Chaque membre contribue pour 25 % à la moyenne des probabilités softmax. La classe de probabilité moyenne maximale est prédite. Il classe correctement 295/300 images (99/100 fire, 98/100 no_fire, 98/100 start_fire). La perte 0,1711 est supérieure à celle du meilleur modèle individuel ; la sélection privilégie le macro-F1, comme précédemment.

Les quatre artefacts rechargés sur Apple MPS reproduisent chacun les 300 classes de validation des sorties Colab. L’écart absolu maximal des probabilités est inférieur à 0,000005. Le CSV du challenge contient 400 identifiants uniques : 135 fire, 151 no_fire et 114 start_fire. Il diffère du premier CSV pour 41 images.

## Reproduction

Extraire les modèles existants dans `runs/modeles-colab-20261115/` et les données dans `data/raw/`, puis lancer depuis la racine du projet :

```bash
python tools/ensemble_submission.py --output runs/ensemble-reproduit --device auto
```

Le dossier de sortie doit être nouveau ou ne pas contenir de soumission. L’option `--select-only` compare seulement les probabilités de validation archivées. Le script vérifie les hashes des modèles, les manifestes, l’alignement des images et le rechargement avant l’inférence. Les quatre membres sont déjà inclus dans `modeles-entraines.zip`. Les poids nécessaires représentent environ 520 MiB au total ; les quatre inférences augmentent le coût par rapport au CNN seul.

## Limites

Cette amélioration est une exploration supplémentaire demandée après consultation du premier score public. La comparaison réutilise une validation de 300 images et une seule graine ; son maximum peut être optimiste. Aucun gain sur le score privé n’est garanti. Les vidéos et Grad-CAM du rapport restent ceux du CNN individuel initial, pas des explications de l’ensemble.

## Résultat Kaggle

Soumission validée le 27 novembre 2026 à 23 h 33 sous C-Pixel : **score public 0,880**, **rang 23/24** lors de la consultation. Gain de 7 points de pourcentage par rapport au CNN initial (0,810, rang 24/24). Il s’agit du meilleur des deux dépôts du compte. Le score privé est inconnu. Les détails sont dans `results/ensemble-20261127/kaggle-submission.json`.
