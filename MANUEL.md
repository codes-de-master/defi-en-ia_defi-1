# Manuel du Défi 1

Ce manuel accompagne la [version de remise `v1.0-remise`](https://github.com/codes-de-master/defi-en-ia_defi-1/releases/tag/v1.0-remise). Exécuter les commandes depuis la racine du projet avec Python 3.12, ou utiliser le [notebook Colab](notebooks/01_Defi1_Colab.ipynb).

## Utiliser le dossier de remise Moodle

Extraire `01_Code_et_manuel.zip`, `02_Modeles_etude_initiale.zip` et `03_Modeles_affines_donnees_videos.zip` dans le même dossier. Les trois archives complètent le répertoire `defi1-feux/`. Le rapport Word est aussi fourni à côté des archives. Le fichier `SHA256SUMS.txt` permet de vérifier ces fichiers après téléchargement. Une fois les trois ZIP extraits, passer à la section « Installer et recharger ».

## Récupérer le code et les ressources sur GitHub

1. Télécharger [le ZIP du code final](https://github.com/codes-de-master/defi-en-ia_defi-1/archive/refs/heads/main.zip), extraire le dossier et le renommer `defi1-feux`. On peut aussi utiliser Git.

   ```bash
   git clone https://github.com/codes-de-master/defi-en-ia_defi-1.git defi1-feux
   ```

2. Depuis la [version v1.0-remise](https://github.com/codes-de-master/defi-en-ia_defi-1/releases/tag/v1.0-remise), télécharger les 13 fragments `02_*.zip.part*` et le ZIP entier `03_Modeles_affines_donnees_videos.zip` dans le dossier qui contient `defi1-feux/`. Les 11 fragments de la série 03 permettent aussi de reconstituer ce ZIP. Avec GitHub CLI, la commande suivante récupère les fichiers nécessaires en une fois.

   ```bash
   gh release download v1.0-remise --repo codes-de-master/defi-en-ia_defi-1 --pattern '02_*.zip.part*' --pattern '03_Modeles_affines_donnees_videos.zip'
   ```

3. Depuis le dossier parent de `defi1-feux/`, reconstituer et vérifier les deux archives, puis extraire leur contenu dans le dossier du code.

   ```bash
   python3 defi1-feux/tools/assemble_release.py .
   unzip -n 02_Modeles_etude_initiale.zip
   unzip -n 03_Modeles_affines_donnees_videos.zip
   cd defi1-feux
   ```

L’archive 02 contient les onze modèles de l’étude initiale et l’artefact du CNN utilisé pour la vidéo et Grad-CAM. L’archive 03 contient les checkpoints de l’affinage, les quatre bases, la petite base du prototype, les deux jeux de test, les vidéos sources, les sorties à résolution native et les extraits VLM. Le script accepte aussi les ZIP déjà reconstitués après vérification de leur empreinte.

Les fichiers lourds s’installent sous `runs/` et `data/`. [L’inventaire](ressources/inventaire.json) conserve les tailles, les empreintes SHA256 et les sources Nextcloud des bases. Sur Windows, les deux ZIP peuvent être extraits avec l’Explorateur au même emplacement que le dossier `defi1-feux`.

## Installer et recharger

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m firelab --help
```

Le CNN individuel de référence pour les vidéos et Grad-CAM est `runs/defi1-convnextv2-tiny-A-selected.pth` (111 649 007 octets). SHA256 : `c326131a8e16515eb3eb144c78bac5bbb39d0b0be823b658dd8f2b1b5d2887b6`. Il contient les poids, la configuration, les trois classes et leur ordre, le prétraitement et l'identifiant du manifeste. La bibliothèque `timm` est installée avec le projet. Aucun téléchargement des poids ImageNet n'est nécessaire au rechargement de cet artefact.

```bash
python -m firelab predict --model runs/defi1-convnextv2-tiny-A-selected.pth --image CHEMIN_IMAGE --device auto
```

`auto` choisit CUDA, puis MPS sur Mac, puis CPU. Le score affiché est une probabilité softmax non calibrée. Classes : `fire`, `no_fire`, `start_fire`.

## Reproduire la validation

L’archive 03 fournit les quatre bases A à D et le test local. Si nécessaire, les cinq premières commandes ci-dessous permettent de les télécharger.

```bash
python -m firelab fetch A
python -m firelab fetch B
python -m firelab fetch C
python -m firelab fetch D
python -m firelab fetch test
python -m firelab evaluate --model runs/defi1-convnextv2-tiny-A-selected.pth --manifest results/experiments-20261115/manifests/manifest-A.json --split val --output runs/verification-validation --device auto
```

Les manifestes portables attendent `data/raw/A/DB_A`, et de même pour B–D, ainsi que `data/raw/test/test`. Le chargement vérifie les SHA256 de chaque image. L'identifiant du manifeste A est `557de188c66a935675c76784a5a69767dd3723bc9cd13c42e20faabbe7095b7b`. Le test fourni se reproduit avec `--split test` et un autre dossier de sortie. Ne pas utiliser ce résultat pour choisir de nouveaux réglages.

Les 300 prédictions de validation de Colab ont été reproduites à l'identique après rechargement local sur MPS. Une faible différence numérique de perte est normale entre environnements ; toute différence de classe mérite examen.

## Vidéo et explicabilité

```bash
python -m firelab video --model runs/defi1-convnextv2-tiny-A-selected.pth --source CHEMIN_VIDEO --output runs/nouvelle-video/annotee.mp4 --device auto
python -m firelab xai --model runs/defi1-convnextv2-tiny-A-selected.pth --manifest results/experiments-20261115/manifests/manifest-A.json --split test --output runs/nouvelle-xai --device auto
```

La vidéo annotée conserve la résolution et la cadence source, sans audio. Les trois démonstrations annotées H.264 s’ouvrent depuis le Word et figurent dans `rapport/videos_annotees/`. Les vidéos annotées à résolution native sont dans `runs/video-final-convnextv2/` après extraction de l’archive 03. Les CSV, les rapports JSON et les planches correspondantes sont dans `results/video-final-convnextv2/` sur GitHub. Grad-CAM explique la classe prédite sur des images exclues de l'entraînement ; il ne produit pas une segmentation.

## Soumission Kaggle à 98,5 %

La soumission de 400 images est dans `submission.csv`, à la racine du dossier extrait. Elle a obtenu 98,5 % et la 5ᵉ place au classement public le 28 novembre 2026 sous C-Pixel. Les résultats des treize essais de la dernière série figurent dans `results/top5-search-20261128/kaggle-results.json`.

Le checkpoint de la troisième époque utilise les bases A à D dédupliquées. Le script calcule les probabilités à 224 pixels sur huit vues. Le mélange des quatre vues de référence contribue pour 25 % et celui des quatre recadrages décentrés pour 75 %. Le checkpoint est inclus sous `runs/union-finetune-epoch3-snapshot/model.pth` dans l’archive 03.

Après extraction des deux archives de la version GitHub, exécuter depuis `defi1-feux/`.

```bash
python -m tools.reproduce_best_kaggle --output runs/submission-reproduite.csv --device auto
```

Le script vérifie le checkpoint et l’identité du lot d’images. Le SHA256 du CSV attendu est `cb3078404f5e83e2d3dca89ab020a7ac119a506e85a3f54e9645812174134994`. Le champ `reference_identical` indique si les 400 décisions et leur ordre reproduisent le fichier remis. La soumission de l’ensemble initial à 88 % figure dans `results/ensemble-20261127/`. Pour les derniers essais, le test local a servi de filtre et de critère secondaire. Le choix final a utilisé le classement public.

## Relancer les expériences et le VLM

Les quatre manifestes communs sont conservés dans `results/experiments-20261115/manifests/`. Les copier dans un NOUVEAU dossier `runs/ETUDE/manifests/`, puis lancer `python tools/run_common_study.py --study runs/ETUDE --accelerator gpu` sur Colab. Sur CPU/Mac, remplacer `gpu` par `auto`. Les configurations et critères de sélection sont décrits dans `rapport/EXPERIENCES.md`. Les sorties terminées sont réutilisées ; un run incomplet est signalé sans écrasement.

Pour Qwen : installer `python -m pip install -e '.[vlm]'`, disposer d'un GPU compatible et suivre la section VLM du notebook. Commande : `python -m firelab vlm --source EXTRAIT_VIDEO --output runs/nouveau-vlm --max-new-tokens 768`. Le premier lancement télécharge les poids Qwen. L'exécution de référence est en FP16 sur T4 ; les versions, paramètres, prompt et descriptions sont dans `results/vlm/complet_768/`. Les trois extraits utilisés sont dans `data/vlm_inputs/` après extraction de l’archive 03.

## Vérifications

Exécuter les huit tests automatisés avec `python -m unittest discover -s tests -v`. Les versions de l’environnement Colab figurent dans `results/experiments-20261115/pip-freeze.txt` sur GitHub.


## Refaire les expériences complémentaires

L’analyse est dans `rapport/COMPLEMENTS.md`. Les essais, les mesures vidéo et les figures se trouvent dans `results/complements-20261128/`.

### Étude Optuna

```bash
python -m pip install -e '.[optuna]'
python -m tools.optuna_convnext_head search --output runs/optuna-reproduction --trials 16 --device auto --wandb-offline runs/journal-optuna
python -m tools.optuna_convnext_head export --head results/complements-20261128/optuna/tete-optimisee.pth --output runs/optuna-exportee.pth
python -m firelab evaluate --model runs/optuna-exportee.pth --manifest results/experiments-20261115/manifests/manifest-A.json --split val --output runs/optuna-validation --device auto
```

Le script d’export vérifie l’empreinte du modèle de départ de l’archive 02 et restaure l’artefact complet. Le suivi WandB de cette étude reste hors ligne.

### Activations et vidéo

```bash
python -m tools.view_convnext_layers --model runs/union-finetune-epoch3-snapshot/model.pth --manifest runs/union-finetune-epoch3-snapshot/manifest.json --examples results/experiments-20261115/final/xai/xai.json --output runs/couches-affinage --device auto
python -m firelab video --model runs/defi1-convnextv2-tiny-A-selected.pth --source data/videos/204361-924209264_medium.mp4 --output runs/video-960/annotee.mp4 --max-width 960 --batch-size 4 --device auto
```

Les lots de quatre améliorent le débit mesuré sur fichiers locaux. Ils ajoutent un délai d’attente possible en capture réelle.
