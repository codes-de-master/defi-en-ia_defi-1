# Explicabilité du modèle final ConvNeXt V2 Tiny

Douze cartes Grad-CAM ont été produites sur le test fourni : deux succès et deux erreurs par classe réelle, sélectionnés avec une graine fixe parmi les cas disponibles. Les images sont exclues de l'entraînement par le manifeste et les groupes SHA/dHash. Les cartes expliquent le **logit de la classe prédite**, y compris lorsqu'elle est fausse. Aucune carte n'est nulle dans cet échantillon.

Les figures sont dans `results/experiments-20261115/final/xai/`. La carte provient de la dernière convolution du réseau et est interpolée à la résolution d'entrée. Les couleurs rouges désignent une contribution positive relative plus forte pour la prédiction expliquée ; leur intensité n'est pas comparable quantitativement entre images. Une région bleue n'établit pas l'absence d'objet.

## Lecture des exemples

| Figure | Décision et score | Observation visuelle assistée |
|---|---|---|
| 000_fire_error | `fire` → `no_fire`, 98,8 % | La carte souligne la forêt à gauche et le ciel supérieur, et peu le sol déboisé central. Les flammes ne sont pas discernables dans l'entrée 224 × 224 ; l'échec est établi par rapport au label fourni, dont la sémantique mérite examen. |
| 001_fire_error | `fire` → `start_fire`, 51,4 % | La contribution maximale se situe sur la limite entre le relief et le panache, près de petites zones orangées. Le réseau privilégie la classe de fumée malgré des indices de flammes. |
| 002_fire_correct | `fire`, 92,7 % | La carte recouvre une partie de la colonne lumineuse à droite, mais aussi l'eau en bas à gauche. Une bonne prédiction n'implique pas une attention exclusivement portée aux flammes. |
| 003_fire_correct | `fire`, 51,9 % | Le maximum est proche des véhicules et de la route, avec une autre zone à droite du panache. Ces indices de contexte peuvent contribuer à la décision ; la carte ne prouve pas leur rôle causal. |
| 004_no_fire_error | `no_fire` → `fire`, 47,2 % | Dans cette chambre, la carte souligne surtout le panneau mural coloré à droite. Couleurs chaudes et textures constituent des indices parasites possibles. |
| 005_no_fire_error | `no_fire` → `fire`, 74,4 % | La carte insiste sur les rideaux et les cadres d'un décor de Noël. Des bougies sont également visibles : la distinction entre une petite flamme domestique et un incendie forestier doit être précisée dans la définition des labels. |
| 006_no_fire_correct | `no_fire`, 99,7 % | Les zones saillantes concernent des rochers et des bords de la végétation. La carte décrit des indices pour cette classe, sans fournir une preuve visuelle de l'absence de feu dans toute l'image. |
| 007_no_fire_correct | `no_fire`, 62,7 % | Le maximum se situe sur l'animal au premier plan. Le réseau peut utiliser un objet de contexte pour reconnaître une scène sans incendie. |
| 008_start_fire_error | `start_fire` → `no_fire`, 91,8 % | La carte est centrée sur les conifères devant une scène voilée ; le panache diffus supérieur est peu souligné. La classe sans feu est prédite avec une forte confiance malgré le label fumée. |
| 009_start_fire_error | `start_fire` → `no_fire`, 79,1 % | La carte met en avant le ciel clair supérieur et une bande basse. La scène urbaine est voilée et ambiguë à cette résolution ; la carte ne permet pas de distinguer fumée et brouillard. |
| 010_start_fire_correct | `start_fire`, 94,7 % | Le maximum recouvre une zone du voile devant l'entrée du bâtiment et une silhouette. La fumée est compatible avec la décision, mais la contribution des autres éléments reste indissociable sur cette carte. |
| 011_start_fire_correct | `start_fire`, 98,2 % | La carte recouvre une partie basse et centrale d'un large panache. Elle n'en couvre pas tout le contour, ce qui est attendu pour une explication de classification. |

## Interprétation et limites

Ces exemples montrent des décisions compatibles avec les flammes ou la fumée, mais aussi un recours possible au décor, aux véhicules, aux animaux ou aux couleurs. Ils ne suffisent pas à mesurer leur fréquence dans l'ensemble du test. L'échantillon est stratifié pour montrer autant de succès que d'erreurs : il ne représente pas leur proportion réelle.

La confiance softmax n'est pas calibrée : les erreurs à 98,8 % et 91,8 % illustrent qu'un score élevé ne garantit pas la correction. Il faudrait une étude de calibration distincte pour interpréter ces probabilités comme des fréquences de succès.

Grad-CAM fournit une explication locale et approximative, sans boîte englobante ni masque de segmentation. Des tests d'occultation ou des images contrefactuelles seraient nécessaires pour renforcer une interprétation causale. Les observations ci-dessus sont une lecture visuelle assistée à relire par l'étudiant, pas une annotation humaine indépendante.

Source méthodologique : [Selvaraju et al., Grad-CAM](https://arxiv.org/abs/1610.02391).
