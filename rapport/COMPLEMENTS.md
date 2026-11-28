# Expériences complémentaires du 28 novembre 2026

## Recherche Optuna et comparaison des hyperparamètres

La tête à trois classes de ConvNeXt V2 Tiny a été réentraînée à partir d’une initialisation aléatoire commune. L’extracteur gelé de l’étude sur A a calculé une seule représentation par image, sans augmentation, à partir de 1 354 images d’entraînement et des 300 images de la validation commune. Les caractéristiques ont été extraites sur Apple Metal et les têtes ont été entraînées sur CPU. Le test local et Kaggle n’interviennent pas dans ces nouveaux essais.

Les comparaisons suivantes modifient un seul facteur à la fois. La référence utilise Adam, un taux de 0,001, des lots de 16, un dropout nul et un budget de dix époques. La perte de validation détermine l’époque retenue. Le budget de quatre époques correspond aux quatre premières époques de la référence. Avec un même nombre d’époques, une taille de lot différente modifie aussi le nombre de mises à jour de l’optimiseur.

| Configuration | Époque retenue | Perte de validation | Exactitude de validation |
|---|---:|---:|---:|
| Référence | 10 | 0,1189 | 95,67 % |
| Taux 0,0003 | 10 | 0,1377 | 96,33 % |
| Taux 0,003 | 4 | 0,1188 | 96,33 % |
| Lot de 8 | 5 | 0,1181 | 96,33 % |
| Lot de 32 | 10 | 0,1212 | 96,00 % |
| SGD, momentum 0,9 | 10 | 0,1443 | 96,67 % |
| Dropout 0,20 | 9 | 0,1195 | 95,67 % |
| Budget limité à quatre époques | 4 | 0,1288 | 96,00 % |
| Meilleur essai Optuna | 5 | 0,1140 | 96,67 % |

Après seize essais TPE à graine 42, Optuna retient SGD, un taux de 0,006188, un lot de 8 et un dropout de 0,20. La perte baisse de 0,1189 à 0,1140 dans cette expérience. La variante SGD au taux fixe de 0,001 atteint la même exactitude avec une perte plus élevée, d’où l’importance du critère de sélection. La taille de l’échantillon et la graine unique limitent l’interprétation des petits écarts. L’étude concerne la tête et la validation utilisée pour la sélection. Le modèle Kaggle reste le ConvNeXt V2 affiné sur l’union A–D. La répétition journalisée en mode hors ligne dans WandB a reproduit les CSV des essais et des époques.

## Activations intermédiaires

Les cartes couvrent les quatre étages spatiaux de ConvNeXt V2, dont la résolution passe de 56 × 56 à 7 × 7. La planche comporte un exemple réussi de chaque classe et une erreur déjà documentée avec Grad-CAM. Chaque panneau montre le canal dont l’activation varie le plus spatialement dans cet étage, avec une échelle de couleurs propre au canal. Les premiers étages conservent davantage de détails locaux, dont les contours des arbres et les textures. Les derniers étages représentent des zones plus larges et moins précisément localisées. Les valeurs sont des activations du réseau. Grad-CAM reste l’analyse de contribution à une classe donnée.

Les deux planches décrivent respectivement le CNN initial sur A et le checkpoint affiné de l’époque 3. Dans les deux cas, la figure utilise la vue entière de chaque image. Les quatre exemples viennent du test local et servent uniquement à l’illustration.

## Cadence vidéo et limites

Le mode par lots de quatre garde le prétraitement d’inférence et réécrit la vidéo en 960 × 540. Sur Apple Metal, le débit de bout en bout est de 49,91, 35,28 et 32,99 images/s pour les trois fichiers, à comparer aux cadences sources de 29,97, 25 et 29,97 images/s. Toutes les 1 483 images sont conservées et les 1 483 classes correspondent à celles du premier essai. Les MP4 H.264 fournis ont été réencodés après la mesure et vérifiés image par image pour le comptage et la cadence.

Le débit est mesuré en lisant des fichiers locaux. Le 95e centile du temps de traitement d’un lot varie de 85 à 129 ms, hors attente d’acquisition des quatre images d’une caméra. La cadence moyenne observée ne suffit donc pas à garantir une latence image par image en capture directe.

## Lecture des scores Kaggle et du test local

Le classement public de 98,5 % et le rang 5 observés le 28 novembre sont conservés pour le CSV soumis. Les derniers essais de recettes ont utilisé la validation comme critère principal, le test local comme filtre et critère secondaire, puis le retour du classement public pour choisir la meilleure soumission. Les 194 réussites sur 226 du test local sont une mesure descriptive sur un jeu qui a influencé ce choix. Une estimation indépendante demanderait de nouvelles images, séparées avant tout réglage. L’expérience Optuna ci-dessus utilise uniquement la validation pour choisir sa configuration et ne change pas les résultats Kaggle.
