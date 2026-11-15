# Descriptions des trois extraits avec Qwen3 VL

Les trois vidéos fournies ont été traitées avec **Qwen3-VL-4B-Instruct**, sans réentraînement, dans une session Google Colab équipée d'un **Tesla T4**. Les descriptions complètes et leurs paramètres sont conservés dans `results/vlm/complet_768/`. L'examen visuel ci-dessous est une analyse assistée par IA des images échantillonnées ; il doit être relu et validé par l'étudiant.

## Protocole et reproductibilité

Pour chaque vidéo, un extrait commence à la seconde 3 et dure environ huit secondes. Il est redimensionné à 640×360 avant transfert. Le prétraitement conserve six images pour les deux extraits à 29,97 FPS et huit images pour celui à 25 FPS, avec leurs horodatages. Le modèle reçoit cette séquence d'images, sans audio, avec un prompt identique demandant quatre rubriques : flammes, fumée, contexte et évolution temporelle. Le prompt demande aussi de signaler les incertitudes et de ne pas inventer de cause ou de lieu.

La révision des poids est `ebb281ec70b05090aa6165b016eac8ec08e71b17`. La passe retenue utilise FP16, une génération gloutonne (`do_sample=False`) et un plafond de 768 nouveaux tokens. Les trois sorties se terminent par un token de fin de séquence, avant ce plafond. Le modèle est chargé une seule fois pour les trois extraits. Le chargement partagé a pris **44,90 s**, hors téléchargement initial des poids.

Une première passe à 256 tokens est conservée dans `results/vlm/initial_256/`. Sa première description se termine au milieu d'une phrase ; les deux autres se terminent par une phrase complète. La seconde passe utilise également FP16 natif, tandis que la première utilisait BF16 émulé sur le T4. Les différences de formulation ne peuvent donc pas être attribuées au seul changement du plafond de tokens. Aucun gain de qualité ou de vitesse n'est présenté comme une ablation contrôlée de ce paramètre.

Les JSON contiennent les hashes des extraits, les images sélectionnées, le prompt, les paramètres et les durées. `runtime.json`, `environment.txt` et `execution_colab.py` documentent l'exécution. Une correction du champ de précision hérité des métadonnées de la première passe est explicitement tracée ; les archives brutes restent dans `runs/`.

## Mesures et contenu des descriptions

| Vidéo source | Durée de l'extrait | Images fournies au VLM | Tokens générés | Génération seule | Résumé de la sortie |
|---|---:|---:|---:|---:|---|
| 204361-924209264_medium.mp4 | 7,97 s | 6 | 465 | 51,57 s | Flammes et fumée visibles, scène forestière |
| 223848_medium.mp4 | 8,00 s | 8 | 224 | 22,71 s | Fumée visible sans flammes, soleil partiellement masqué |
| 8934-215871562_medium.mp4 | 7,97 s | 6 | 163 | 16,20 s | Absence de flammes et de fumée, végétation dégradée |

La génération est mesurée après synchronisation CUDA. Ces durées excluent le chargement des poids, la lecture et le prétraitement des images ainsi que l'écriture des fichiers. Elles ne représentent pas une cadence vidéo de bout en bout.

## Extrait avec flammes et fumée

Le VLM identifie les deux phénomènes clairement visibles sur les six images et décrit la végétation et le ciel. Cette lecture apporte une information utile par rapport au classifieur ConvNeXt, qui attribuait la classe `start_fire` à toutes les images de la vidéo complète malgré les flammes visibles aux instants examinés.

Des détails doivent cependant être contrôlés : les étincelles et les éoliennes mentionnées ne sont pas confirmées sur les images échantillonnées à cette résolution. L'analyse temporelle est aussi fragile : le texte évoque une extension des flammes, puis affirme qu'aucun changement de leur position ou de celle de la fumée n'est visible. La séquence échantillonnée montre pourtant des changements de forme et d'étendue apparente de la fumée. Il faut distinguer mouvement de caméra, fluctuations du feu et propagation réelle.

![Images de l'extrait avec flammes](../results/vlm/frames/204361-924209264_medium_extrait_frames.jpg)

## Extrait avec un panache dense

Le VLM décrit un panache brun-rougeâtre et n'affirme pas voir de flammes. Cette observation concorde avec l'examen des huit images, où aucune flamme distincte n'est évidente. La présence de relief et d'un soleil partiellement masqué est cohérente avec les images.

Les bâtiments et la proximité d'une zone habitée ne sont pas confirmés à la résolution utilisée. La vitesse qualifiée de lente et la direction du panache restent des appréciations non mesurées. Le mouvement apparent et l'évolution du voile sont visibles, mais aucune estimation du vent ou de la propagation du feu n'est justifiée par cet essai.

![Images de l'extrait avec panache](../results/vlm/frames/223848_medium_extrait_frames.jpg)

## Extrait sans combustion active visible

Le VLM n'indique ni flammes ni fumée. Cela concorde avec les six images examinées et avec les prédictions `no_fire` du prototype ConvNeXt V1 sur la vidéo complète. Le modèle final ConvNeXt V2, en revanche, prédit majoritairement `start_fire` sur cette séquence ; le VLM apporte ici une observation différente, sans que trois extraits permettent de conclure à une supériorité générale. La description des troncs peu feuillus et du sol exposé est globalement pertinente.

Le petit bâtiment mentionné n'est pas confirmé sur les images utilisées. Les hypothèses d'incendie passé ou de déforestation restent des interprétations possibles, pas des faits établis par les seules images. Enfin, la formulation « sans mouvement » est trop générale : il n'y a pas d'activité de combustion visible, mais la caméra se déplace et le cadrage change.

![Images de l'extrait sans combustion active](../results/vlm/frames/8934-215871562_medium_extrait_frames.jpg)

## Bilan et limites

Sur ces trois exemples, le VLM décrit correctement la présence ou l'absence de flammes et de fumée sur les images examinées. Il enrichit la lecture de la scène, tout en ajoutant des détails non vérifiés et des affirmations temporelles discutables. La consigne d'exprimer les incertitudes n'est donc pas toujours respectée.

Cet ensemble de trois extraits ne permet pas d'estimer une accuracy, une robustesse générale ou un gain quantifié par rapport au CNN. Le sous-échantillonnage, la compression et la résolution peuvent masquer de petits foyers. Une description ne fournit pas de boîte de localisation, et l'absence de phénomène dans quelques images ne prouve pas son absence pendant toute la vidéo. Les grilles CSV d'analyse qualitative sont proposées pour relecture par l'étudiant ; aucune annotation humaine exhaustive n'est revendiquée.
