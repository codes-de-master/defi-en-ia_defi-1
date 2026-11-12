# Première analyse des cartes Grad CAM

Modèle : ConvNeXt Tiny V1, préentraîné ImageNet puis tête entraînée sur 78 images de la petite base. Les douze figures sont dans `runs/convnext_tiny-small-01/xai/`, avec l'index `xai.json`. Les exemples viennent du test, après sélection du modèle sur validation. Les labels cités sont ceux du dataset fourni ; ils ne constituent pas une nouvelle annotation humaine.

## Image étiquetée feu prédite sans feu

Figure `000_fire_error.png` : le modèle prédit `no_fire` avec un score de 88 %. La carte souligne principalement la partie supérieure de la scène forestière. Le sol au premier plan contribue peu positivement à cette classe sur cette carte. Aucun foyer très évident n'apparaît à la résolution affichée ; l'image mérite une vérification de son annotation et de son contexte original avant de conclure sur la cause de l'erreur. Le score élevé ne garantit pas que la prédiction respecte le label fourni.

## Image étiquetée fumée prédite feu

Figure `008_start_fire_error.png` : le modèle prédit `fire` avec un score de 48 %. La contribution positive se concentre sur une petite zone lumineuse dans la moitié inférieure droite, alors que des voiles clairs sont visibles dans une partie plus large de la scène. Cet exemple illustre une confusion entre les classes feu et fumée et suggère d'examiner les petits foyers, les zones lumineuses et l'ambiguïté des annotations. La carte seule ne permet pas d'établir que cette zone cause l'erreur.

## Bonne classe sans focalisation évidente sur un objet

Figure `011_start_fire_correct.png` : `start_fire` est correctement prédit avec un score de 46,1 %. La scène apparaît globalement voilée. Les contributions sont surtout périphériques, sans contour d'objet net. Une bonne prédiction peut donc s'accompagner d'une explication diffuse ; elle ne démontre pas que le réseau a localisé précisément la fumée.

## Limites et suite de l'analyse

Grad-CAM explique les contributions positives à la classe **prédite** à partir d'une couche spatiale de faible résolution, ensuite interpolée. Les couleurs sont normalisées par image : leur intensité ne se compare pas directement entre deux exemples. Examiner les douze figures, vérifier les annotations ambiguës, puis compléter les observations sur feu, fumée et arrière-plan. Ces trois commentaires constituent une première lecture qualitative, sans annotation de localisation ni preuve causale.
