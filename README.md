# Défi 1 — Feux de forêt, vidéo, XAI et VLM

Projet de travail autonome, basé sur les supports du cours. Les originaux copiés dans `references/` restent inchangés. Classification et XAI utilisent le **même manifeste**, les **mêmes classes** et le **même prétraitement**. Aucune performance scientifique n'est revendiquée avant exécution sur les données du cours.

**Étude complète exécutée :** ResNet18 sur A–D, comparaison de VGG16, EfficientNetV2-S, ViT-B/16 et ConvNeXt V2 Tiny, puis trois variantes de réglage. Modèle final : ConvNeXt V2 Tiny sur A, macro-F1 de validation **95,36 %** et accuracy de test **76,11 %**. Trois vidéos annotées, douze Grad-CAM et trois descriptions Qwen3-VL sont disponibles. Voir [`rapport/COMPARAISONS.md`](rapport/COMPARAISONS.md), [`rapport/VIDEO_FINAL.md`](rapport/VIDEO_FINAL.md), [`rapport/XAI_FINAL.md`](rapport/XAI_FINAL.md) et [`MANUEL.md`](MANUEL.md). Soumission Kaggle validée le 27 novembre 2026 sous C-Pixel : score public 0,810 (81 %), rang 24 sur 24 équipes lors de la consultation. Ce classement est provisoire ; le leaderboard public utilise environ 50 % du test du challenge.

Les métriques, figures, découpages et le CSV de cette première exécution sont également conservés dans [`results/`](results/README.md), pour consultation après clonage du dépôt. Les poids et les jeux d'images sont disponibles dans le dossier de travail local ou peuvent être reproduits avec les commandes ci-dessous.

## Démarrage Colab

1. Utiliser le ZIP `defi1-feux-colab.zip` fourni, ou le régénérer avec `python tools/package_project.py`, puis le placer dans Google Drive.
2. Ouvrir `notebooks/01_Defi1_Colab.ipynb` dans Colab et sélectionner un GPU.
3. Exécuter les cellules dans l'ordre. Les résultats sont écrits dans un dossier persistant sur Drive.

Le notebook couvre téléchargement, audit, découpage, premier entraînement, comparaison, test, soumission, XAI, vidéo et VLM. Les sections d'expériences et VLM sont à lancer séparément pour maîtriser le temps de calcul.

La procédure de connexion du navigateur à une session Colab est décrite dans [`rapport/COLAB.md`](rapport/COLAB.md). Le rapport est rédigé par Théau Pauwels et Alexis Michel et doit être déposé sur Moodle pour le **28 novembre 2026** ; voir [`rapport/REMISE.md`](rapport/REMISE.md).

## Démarrage local

Python 3.10 ou plus récent requis (3.12 utilisé pour les vérifications locales).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m firelab --help
```

Toutes les commandes suivantes partent de la racine de ce projet.

### 1. Télécharger et examiner les données

```bash
python -m firelab fetch small
python -m firelab fetch test
```

Chaque archive est conservée avec son SHA-256 et l'URL d'origine. Une extraction existante n'est pas écrasée. Repérer les dossiers contenant directement `fire/`, `no_fire/`, `start_fire/`. Les archives peuvent ajouter un niveau : adapter les chemins suivants à l'arborescence réellement obtenue.

```bash
python -m firelab audit --base small=data/raw/small/small --base test=data/raw/test/test --output data/audit-small
```

Pour les quatre bases du cours : télécharger `A`, `B`, `C`, `D` avec `fetch`, puis passer quatre fois `--base NOM=chemin`. **Ne pas supposer** que small/medium/big sont synonymes de BD1–BD4. L'audit fournit effectifs, images illisibles, dimensions minimales, groupes de similarité et planches d'exemples. Vérifier manuellement annotations, scènes et diversité avant de choisir les expériences.

### 2. Créer un découpage figé

```bash
python -m firelab prepare --train-root data/raw/small/small --test-root data/raw/test/test --output data/manifest-small.json
```

Le découpage est groupé, reproductible (graine 42), vise 20 % de validation et maintient chaque classe dans les deux ensembles. SHA-256 identiques et dHash proches (distance ≤ 4 par défaut) sont regroupés. Les images d'entraînement appartenant à un groupe du test sont exclues ; le test reste intact. Les annotations contradictoires sur des images identiques bloquent la préparation.

Les similarités dHash sont une heuristique : examiner les groupes de l'audit, surtout les images très uniformes. **L'indépendance entre vidéos nécessite leurs identifiants source**. Si disponibles, fournir un CSV `path,group` à `--groups-csv`, avec des chemins tels que `train/fire/image.jpg,video_001` ou `test/start_fire/image.jpg,video_002`. Une même vidéo doit garder le même groupe, même entre classes et ensembles. Ne pas modifier le seuil pour améliorer un score ; documenter tout changement de protocole sous un nouveau manifeste.

Un manifeste existant n'est pas écrasé. Il contient chemins relatifs, labels, hashes, dimensions et groupes. Il est vérifié avant entraînement et évaluation. En cas de déplacement du projet, utiliser `--train-root` et `--test-root` pour relocaliser les données.

### 3. Entraîner le premier modèle

```bash
python -m firelab train --config configs/baseline.json --manifest data/manifest-small.json --run runs/resnet18-small-01
```

La configuration de départ : ResNet18 ImageNet, backbone gelé, tête à trois classes, Adam, LR 0.001, batch 16, maximum 10 époques. Les statistiques BatchNorm du backbone gelé restent fixes. Seul l'entraînement reçoit recadrage aléatoire et miroir. Validation, test, XAI, vidéo et Kaggle partagent redimensionnement et normalisation ImageNet.

Activer WandB avec `"wandb": true` dans une copie de la configuration, puis `wandb login` (ne pas écrire de clé dans le code). CSV et figures restent disponibles sans WandB. L'arrêt anticipé et le meilleur checkpoint surveillent `val_loss`.

Chaque run non réutilisable contient : configuration, manifeste, environnement Python, matériel, courbes, métriques de validation, matrice de confusion, prédictions, checkpoint Lightning et `model.pth` autonome. Ce dernier inclut architecture, classes, prétraitement, poids et identité du découpage. La validation est refaite après rechargement de cet export.

### 4. Comparer et optimiser

Dupliquer `configs/baseline.json`, changer `model` et le nom du run. Architectures disponibles : `resnet18`, `vgg16`, `efficientnet_b0`, `efficientnet_v2_s`, `convnext_tiny`, `convnextv2_tiny`, `vit_b_16`. ViT exige 224×224 ; le Grad-CAM fourni exige un CNN. `convnext_tiny` est **ConvNeXt V1**, pas ConvNeXt V2.

La comparaison complémentaire utilise les quatre variantes nommées dans le canevas, avec ResNet18 comme cinquième modèle. `convnextv2_tiny` utilise timm et les poids `convnextv2_tiny.fcmae_ft_in1k` ; les résultats du prototype V1 restent séparés.

Utiliser le même manifeste pour comparer les architectures. Étudier ensuite l'effet des bases avec un manifeste par base et un test externe commun ; les validations entre bases différentes ne forment pas un classement équitable. Examiner learning rate, optimiseur, batch, dropout et fine-tuning (`freeze_backbone=false`). Conserver les configurations de chaque essai.

```bash
python -m firelab compare --runs runs --output runs/comparison.csv
python -m pip install -e '.[optuna]'
python -m firelab optimize --config configs/baseline.json --manifest data/manifest-small.json --output runs/optuna-small --trials 10
```

La comparaison est regroupée par manifeste et triée par perte de validation. Optuna minimise la perte de validation sans évaluer le test. La taille du modèle et la latence dépendent du matériel ; les temps de forward excluent lecture et prétraitement. Les métriques d'entraînement utilisent les augmentations, contrairement à celles de validation. Les courbes seules ne suffisent pas à expliquer une amélioration.

### 5. Test final et CSV Kaggle

```bash
python -m firelab evaluate --model runs/resnet18-small-01/model.pth --manifest data/manifest-small.json --output runs/resnet18-small-01/test
python -m firelab fetch kaggle
python -m firelab submit --model runs/resnet18-small-01/model.pth --folder data/raw/kaggle/test --output runs/submission.csv
```

Adapter le chemin Kaggle après extraction. Le générateur attend 400 images, des IDs uniques et les labels avec underscores ; il n'envoie rien en ligne. Soumettre manuellement sur la page du challenge fournie par le cours. Noter score, classement et date dans le rapport. Ne pas régler les hyperparamètres sur le test ou le classement public.

### 6. XAI sur images exclues de l'entraînement

```bash
python -m firelab xai --model runs/resnet18-small-01/model.pth --manifest data/manifest-small.json --split test --output runs/resnet18-small-01/xai
```

Le script explique la classe prédite avec Grad-CAM sur la dernière convolution. Il sélectionne au plus deux succès et deux erreurs par vraie classe, s'ils existent. Figures et index JSON conservent les chemins et scores. Les cartes nulles sont signalées. Analyser feu/fumée, arrière-plan, soleil, nuages, reflets et autres indices parasites ; ces éléments sont des pistes d'analyse, pas des résultats présupposés. La carte ne prouve ni localisation exacte ni causalité.

### 7. Vidéo et VLM

Choisir une vidéo forestière indépendante des données d'entraînement et indiquer sa provenance.

```bash
python -m firelab video --model runs/resnet18-small-01/model.pth --source data/videos/foret.mp4 --output runs/video/foret_annotee.mp4
python -m pip install -e '.[vlm]'
python -m firelab vlm --source data/videos/foret.mp4 --start 0 --seconds 8 --output runs/vlm/extrait-01
```

L'annotation vidéo produit un MP4 sans audio, un CSV par frame et des mesures de FPS global et forward. La cadence de sortie est celle de l'entrée. Le JSON indique si la cadence globale atteint celle de la source sur le matériel utilisé ; aucune promesse de temps réel n'est faite avant mesure.

La branche VLM doit être lancée dans une **session CUDA séparée ou libérée des modèles précédents**. Elle télécharge Qwen3-VL-4B-Instruct seulement à son invocation et extrait au plus 15 secondes, redimensionnées à 640 pixels maximum. L'inférence échantillonne environ 1 image/s, au plus 16 images. Les petits départs de feu peuvent être perdus par ce sous-échantillonnage : le signaler dans l'analyse.

Les sorties comprennent l'extrait, le prompt, la description, la révision du modèle, les paramètres, le temps de chargement et de génération et une grille CSV à remplir après visionnage humain. Analyser plusieurs extraits : sans feu, fumée, flammes, cas ambigu. Évaluer séparément les descriptions et le classifieur. Si manque de mémoire : réduire durée et résolution avant de changer de modèle, puis consigner ce changement.

La limite de génération est configurable avec `--max-new-tokens` (512 par défaut). Le JSON indique le nombre de tokens générés et si la limite a été atteinte. Lors de la première exécution Colab, la première description à 256 tokens était coupée au milieu d'une phrase. Une seconde passe conservée séparément utilise 768 tokens avec le même modèle, les mêmes images et le même prompt. Elle utilise aussi FP16 natif sur le T4, au lieu du BF16 émulé de la première passe : les changements de texte ne sont donc pas une mesure isolée de l'effet du budget de tokens.

Les trois descriptions finales, les paramètres, l'environnement et le runner exécuté sont dans `results/vlm/complet_768/`. L'archive Colab brute reste dans `runs/`. Pour importer une nouvelle archive de cette exécution : `python tools/import_vlm_results.py runs/defi1-vlm-resultats-20261115-corriges.zip`. Les grilles `analyse_qualitative.csv` et `rapport/VLM.md` doivent être relues par l'étudiant.

### 8. Rapport et remise

Compléter `rapport/RAPPORT.md` au fil des expériences et reporter le texte dans le canevas Word original avant remise. Aucun résultat n'est prérempli comme s'il avait été obtenu.

`rapport/RESULTATS.md` rassemble les mesures réellement présentes sur disque ; le régénérer avec `python tools/update_results.py` après de nouvelles expériences. `rapport/ANALYSE_XAI.md` commente trois cartes issues du premier modèle sélectionné. Le ZIP Colab contient le code et les supports ; les données et poids restent dans ce dossier local et ne sont pas intégrés à ce ZIP.

Inclure code, notebook, configurations, manifeste, environnement, modèle sélectionné, figures et liens vers vidéos/données accessibles à l'encadrement. Éviter de remettre l'environnement virtuel et les caches. Tester les liens et rejouer prédiction/évaluation dans une nouvelle session. Fournir ce README comme manuel avec les chemins propres à la remise.

## Vérifications automatiques

```bash
python -m unittest discover -s tests -v
```

Le test d'intégration utilise des motifs aléatoires et un ResNet18 sans poids ImageNet, pour vérifier entraînement court, rechargement, métriques, Grad-CAM, CSV et vidéo sans accès réseau. **Ce test ne mesure aucune capacité de détection de feu.** Le mode `configs/smoke.json` n'est pas une configuration à présenter dans les résultats scientifiques.

## Références techniques

- [Poids et architectures Torchvision](https://docs.pytorch.org/vision/stable/models.html)
- [Meilleur checkpoint Lightning](https://lightning.ai/docs/pytorch/stable/optional-api/api/lightning.pytorch.callbacks.ModelCheckpoint)
- [Qwen3-VL-4B-Instruct — utilisation officielle](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
- [Préparation vidéo officielle Qwen3-VL](https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-utils/README.md)

Les versions effectivement utilisées sont consignées dans chaque run. Les résultats restent à produire avec les données du cours ; le projet peut être utilisé sans connexion WandB.

### Comparaison contrôlée des bases A–D

L'étude complémentaire utilise une validation commune de 300 images et un regroupement global des similarités. Le protocole, les limites et les étapes reproductibles figurent dans [rapport/EXPERIENCES.md](rapport/EXPERIENCES.md). Le lanceur `tools/run_common_study.py` compare les bases, les architectures du canevas (dont ConvNeXt V2 Tiny), puis trois configurations d'optimisation. Les résultats de cette étude sont séparés du prototype sur la petite base.

Le rapport Word rempli est [`rapport/Rapport_Defi1_Theau_Pauwels.docx`](rapport/Rapport_Defi1_Theau_Pauwels.docx). Un dossier local prêt pour la relecture et la remise est généré sous `dist/defi1-remise/` (hors Git), avec le code, le manuel, les onze modèles, les données et les vidéos. Les analyses visuelles restent à relire et le dépôt Moodle à effectuer par l’étudiant.

## Amélioration par ensemble

La seconde soumission, par moyenne des probabilités de ConvNeXt V2 A, ViT A et ResNet18 B/C, obtient **0,880 (88 %)** sur Kaggle, au **rang provisoire 23/24**, le 27 novembre 2026. Le premier CNN seul reste à 0,810 (rang 24/24 lors de son dépôt). La validation commune de l’ensemble atteint 98,34 % de macro-F1 (295/300 décisions correctes). Voir `rapport/ENSEMBLE.md` et `results/ensemble-20261127/`.
