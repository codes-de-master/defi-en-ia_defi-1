# Étude complémentaire du 15 novembre 2026

Protocole fixé avant les nouveaux entraînements : bases A–D regroupées avec un seuil dHash de 4, exclusion de tous les groupes touchant le test fourni, dédoublonnage SHA256 et validation commune de 300 images (100 par classe). La sélection de ces images utilise uniquement leurs classes et groupes, sans prédictions. Chaque base conserve son propre entraînement ; les groupes de validation sont retirés de toutes les bases. Les identifiants et effectifs figurent dans `results/experiments-20261115/protocol.json`.

La validation provient de l'union des quatre bases. Elle permet une comparaison contrôlée, mais n'est pas une estimation d'un déploiement sur une source entièrement indépendante. Les séquences d'origine étant inconnues, le regroupement visuel ne garantit pas leur indépendance.

1. ResNet18 préentraîné, backbone gelé, Adam, LR 0,001, batch 16, maximum 10 époques, patience 3, seed 42 pour A–D.
2. Meilleur checkpoint de chaque entraînement sélectionné sur la perte de validation. Comparaison des configurations par macro-F1 sur la validation commune, puis perte en cas d'égalité. Accuracy, rappel par classe, temps et taille sont également conservés.
3. Comparaison d'architectures sur la base sélectionnée, puis optimisation limitée, toujours sur cette validation. Aucun score de test n'intervient dans ces décisions.
4. Évaluation finale du modèle retenu sur les 226 images du test, puis nouvelle soumission CSV, XAI et vidéos.

Le test avait déjà été évalué pour le prototype entraîné sur la petite base : les nouveaux résultats constituent donc une réévaluation sur un test déjà consulté, et non une première estimation aveugle. Les observations antérieures ne doivent pas piloter le choix des nouveaux hyperparamètres.

Les premiers résultats sur la petite base et les descriptions VLM restent des expériences distinctes. Aucune valeur des entraînements complémentaires n'est renseignée avant leur exécution effective.

## Architectures et recherche limitée

La comparaison complète ajoute VGG16, EfficientNetV2-S, ViT-B/16 et ConvNeXt **V2** Tiny au ResNet18 de référence. ConvNeXt V2 utilise `timm` et les poids `convnextv2_tiny.fcmae_ft_in1k` (ImageNet-1k), avec une tête à trois classes. Les autres modèles utilisent les poids `DEFAULT` de torchvision ; leurs préentraînements et recettes ne sont donc pas strictement identiques. Il s'agit d'une comparaison de systèmes préentraînés, pas d'une ablation de la seule architecture. Source de la variante V2 : [fiche du modèle publiée par timm](https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in1k).

Après sélection de l'architecture, trois variantes sont prévues, avec la même limite de dix époques et patience trois : tête seule avec LR 0,0001 ; tête seule avec LR 0,003 ; fine-tuning complet avec LR 0,00001 et batch 8. Ce dernier change simultanément le gel, le LR et le batch : son résultat compare une configuration complète et ne permet pas d'attribuer une variation à un seul facteur. L'optimiseur reste Adam ; la recherche n'est pas exhaustive et ne prétend pas établir son optimalité.

Pour reproduire, créer les manifestes avec `firelab.experiments.common_manifests`, puis lancer `python tools/run_common_study.py --study CHEMIN_ETUDE --accelerator gpu`. Un run incomplet est conservé pour examen ; le lanceur reprend uniquement les runs déjà terminés sans les écraser.

Le prétraitement commun 224 × 224 facilite la comparaison à budget spatial identique. Il ne reproduit pas toutes les recettes officielles : [les poids EfficientNetV2-S de torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_v2_s.html) préconisent notamment 384 × 384 pour l'évaluation. Cette différence limite l'interprétation d'un classement entre architectures et doit être signalée dans le rapport.
