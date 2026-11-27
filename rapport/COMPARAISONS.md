# Comparaisons sur la validation commune

Validation : 300 images, 100 par classe. Identifiant : `8a134ac47d4840acde355331355f1fd42a71f9c76eb536f754d92eabd1484727`.

Les groupes SHA/dHash sont isolés globalement avant toute comparaison. La validation provient de l’union des bases A–D ; elle ne garantit pas une généralisation à une nouvelle source vidéo.

| Base | Train feu | Train sans feu | Train fumée |
|---|---:|---:|---:|
| A | 437 | 462 | 455 |
| B | 456 | 458 | 442 |
| C | 456 | 458 | 442 |
| D | 77 | 1264 | 35 |

## Influence de la base avec ResNet18

| Modèle et configuration | Val loss | Accuracy | Macro-F1 | Rappel feu | Rappel fumée | Époque retenue | Durée s |
|---|---:|---:|---:|---:|---:|---:|---:|
| resnet18-A | 0.2370 | 91.67% | 91.71% | 94.00% | 90.00% | 7 | 125.0 |
| resnet18-B | 0.2803 | 88.67% | 88.60% | 94.00% | 90.00% | 9 | 118.9 |
| resnet18-C | 0.2798 | 91.00% | 91.04% | 91.00% | 90.00% | 9 | 120.0 |
| resnet18-D | 0.7076 | 72.00% | 68.85% | 89.00% | 27.00% | 2 | 77.9 |

## Comparaison des architectures

| Modèle et configuration | Val loss | Accuracy | Macro-F1 | Rappel feu | Rappel fumée | Époque retenue | Durée s |
|---|---:|---:|---:|---:|---:|---:|---:|
| convnextv2_tiny-A | 0.1453 | 95.33% | 95.36% | 97.00% | 97.00% | 7 | 141.8 |
| efficientnet_v2_s-A | 8.9007 | 77.67% | 76.80% | 88.00% | 91.00% | 1 | 75.1 |
| vgg16-A | 0.2658 | 92.33% | 92.34% | 95.00% | 90.00% | 2 | 122.7 |
| vit_b_16-A | 0.1286 | 94.67% | 94.67% | 96.00% | 93.00% | 7 | 664.6 |

## Recherche limitée des hyperparamètres

| Modèle et configuration | Val loss | Accuracy | Macro-F1 | Rappel feu | Rappel fumée | Époque retenue | Durée s |
|---|---:|---:|---:|---:|---:|---:|---:|
| convnextv2_tiny-finetune | 0.1726 | 94.00% | 94.03% | 96.00% | 95.00% | 6 | 411.6 |
| convnextv2_tiny-lr-high | 0.1447 | 95.33% | 95.36% | 97.00% | 98.00% | 2 | 80.3 |
| convnextv2_tiny-lr-low | 0.2591 | 94.67% | 94.70% | 93.00% | 97.00% | 10 | 147.4 |

## Sélection et test final

Base sélectionnée : **A**. Architecture sélectionnée : **convnextv2_tiny**.
Run retenu : `convnextv2_tiny-A`. Règle : Meilleur checkpoint par val_loss ; comparaison par macro-F1 puis val_loss.

Test fourni : accuracy **76.11%**, macro-F1 **67.59%**, perte **0.7560**, sur 226 images.

| Classe | Précision | Rappel | F1 | Effectif |
|---|---:|---:|---:|---:|
| fire | 33.33% | 66.67% | 44.44% | 18 |
| no_fire | 84.68% | 83.33% | 84.00% | 126 |
| start_fire | 83.33% | 67.07% | 74.32% | 82 |

Le test avait déjà été consulté pour le prototype sur la petite base. Les réglages de cette étude sont choisis sur validation et la sélection est sauvegardée avant l’évaluation finale, mais ce test ne constitue plus une estimation entièrement aveugle.

Les temps d’entraînement sont mesurés sur Tesla T4 dans Colab et comprennent la validation et les sauvegardes de checkpoints. Les temps de forward excluent lecture et prétraitement ; ils ne sont pas des FPS vidéo.

Les comparaisons utilisent une graine unique et une recherche limitée. Le fine-tuning complet change également le learning rate et le batch ; son effet ne peut pas être attribué au seul dégel. L’optimiseur et le dropout ne font pas l’objet d’une ablation contrôlée.

Les prétraitements communs utilisent 224 × 224 pixels avec normalisation ImageNet. La recette officielle EfficientNetV2-S recommande une évaluation à 384 × 384 ; le choix commun de 224 × 224 facilite la comparaison de calcul mais peut sous-estimer cette variante. Les recettes de préentraînement diffèrent entre architectures.

La qualité réelle des annotations et l’indépendance des vidéos sources restent des limites. Le dHash est une heuristique de regroupement et peut laisser des images proches dans des groupes distincts.

## Résultat Kaggle du modèle final

Soumission Kaggle validée le 27 novembre 2026 sous C-Pixel : score public 0,810 (81 %), rang 24 sur 24 équipes lors de la consultation. Ce classement est provisoire ; le leaderboard public utilise environ 50 % du test du challenge. La sélection du modèle reste fondée sur la validation commune. Les autres architectures n’ont pas été soumises.

## Amélioration par ensemble

La seconde soumission, par moyenne des probabilités de ConvNeXt V2 A, ViT A et ResNet18 B/C, obtient **0,880 (88 %)** sur Kaggle, au **rang provisoire 23/24**, le 27 novembre 2026. Le premier CNN seul reste à 0,810 (rang 24/24 lors de son dépôt). La validation commune de l’ensemble atteint 98,34 % de macro-F1 (295/300 décisions correctes). Voir `rapport/ENSEMBLE.md` et `results/ensemble-20261127/`.
