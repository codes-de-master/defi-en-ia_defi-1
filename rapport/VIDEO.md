# Classification des trois vidéos fournies

Modèle : ConvNeXt Tiny V1 sélectionné sur validation de la petite base. Inférence sur GPU Apple (MPS), image par image, sans saut de frame. Les scores sont ceux du classifieur et ne constituent pas une annotation humaine.

| Vidéo | Images | FPS source | FPS traitement global | Changements de classe |
|---|---:|---:|---:|---:|
| 204361-924209264_medium.mp4 | 495 | 29.97 | 50.33 | 0 |
| 223848_medium.mp4 | 387 | 25.00 | 30.59 | 35 |
| 8934-215871562_medium.mp4 | 601 | 29.97 | 21.21 | 0 |

## 204361-924209264_medium.mp4

Prédictions par frame : {'start_fire': 495}. Cadence source tenue sur le traitement complet : oui.

## 223848_medium.mp4

Prédictions par frame : {'fire': 82, 'start_fire': 305}. Cadence source tenue sur le traitement complet : oui.

## 8934-215871562_medium.mp4

Prédictions par frame : {'no_fire': 601}. Cadence source tenue sur le traitement complet : non.

## Lecture qualitative et limites

Trois images ont été examinées dans chaque vidéo, à environ 10 %, 50 % et 90 % de sa durée. Il ne s’agit pas d’une annotation exhaustive : aucune accuracy vidéo n’est calculée.

- `204361-924209264_medium.mp4` : des flammes et une fumée importante sont visibles aux instants examinés. Le modèle prédit pourtant `start_fire` sur toutes les frames. Cette stabilité masque donc une confusion possible entre feu et fumée ; elle ne doit pas être présentée comme une réussite de détection de flammes.
- `223848_medium.mp4` : la scène présente une fumée dense sans flammes évidentes aux instants examinés. Les alternances entre `fire` et `start_fire` montrent une instabilité entre ces classes. L’origine exacte et le stade du feu ne sont pas déductibles des seules images.
- `8934-215871562_medium.mp4` : la scène présente une végétation dégradée ou brûlée sans feu ni fumée visibles aux instants examinés. Les effectifs prédits ci-dessus permettent de vérifier si le contexte de végétation brûlée déclenche des alertes. Une annotation complète reste nécessaire avant de chiffrer les erreurs.

La mesure globale comprend décodage, prétraitement, inférence, annotation et encodage après échauffement. La résolution native est conservée pour la sortie, et les MP4 sont sans audio. Le coût d’encodage des vidéos 2560×1440 pèse sur la cadence ; comparer ces temps sans tenir compte de la résolution serait trompeur.

Les vidéos annotées complètes sont dans `runs/video-mps/`, ignoré par Git. Les métriques et CSV légers sont conservés dans `results/video/`. Les trois extraits de huit secondes sont dans `data/vlm_inputs/`. Les descriptions VLM ont ensuite été générées sur Colab T4 ; leur protocole et leur analyse figurent dans [VLM.md](VLM.md).
