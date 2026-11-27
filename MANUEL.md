# Manuel du Défi 1

Exécuter les commandes depuis la racine du dépôt avec Python 3.12 ou une session Colab GPU. Le code source est dans `firelab/` ; les résultats et manifestes portables sont dans `results/experiments-20261115/`. Le notebook et le lanceur documentent les entraînements. Les chemins ci-dessous correspondent au paquet de remise local.

## Installer et recharger

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m firelab --help
```

Le modèle final est `runs/defi1-convnextv2-tiny-A-selected.pth` (111 649 007 octets). SHA256 : `c326131a8e16515eb3eb144c78bac5bbb39d0b0be823b658dd8f2b1b5d2887b6`. Il contient les poids, la configuration, les trois classes et leur ordre, le prétraitement et l'identifiant du manifeste. La bibliothèque `timm` est installée avec le projet. Aucun téléchargement des poids ImageNet n'est nécessaire au rechargement de cet artefact.

```bash
python -m firelab predict --model runs/defi1-convnextv2-tiny-A-selected.pth --image CHEMIN_IMAGE --device auto
```

`auto` choisit CUDA, puis MPS sur Mac, puis CPU. Le score affiché est une probabilité softmax non calibrée. Classes : `fire`, `no_fire`, `start_fire`.

## Reproduire la validation

Télécharger les cinq bases requises ; une extraction existante est conservée.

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

La vidéo annotée conserve la résolution et la cadence source, sans audio. Son CSV fournit classe et probabilités pour chaque image ; son JSON donne les cadences et la provenance. Les sorties finales existantes sont dans `runs/video-final-convnextv2/`. Grad-CAM explique la classe prédite sur des images exclues de l'entraînement ; il ne produit pas une segmentation.

## CSV Kaggle

Le fichier prêt à envoyer est `results/experiments-20261115/final/submission.csv` : 400 lignes, colonnes `id,label`, identifiants uniques. SHA256 : `dc55f3cba31ff94dd8223c619f95b678161f76743ca52669aa5bbd402486397f`. Soumission Kaggle validée le 27 novembre 2026 sous C-Pixel : score public 0,810 (81 %), rang 24 sur 24 équipes lors de la consultation. Ce classement est provisoire ; le leaderboard public utilise environ 50 % du test du challenge. La trace est conservée dans `results/experiments-20261115/final/kaggle-submission.json`.

Pour le régénérer :

```bash
python -m firelab fetch kaggle
python -m firelab submit --model runs/defi1-convnextv2-tiny-A-selected.pth --folder data/raw/kaggle/test --output runs/submission-reproduite.csv --expected 400 --device auto
```

## Relancer les expériences et le VLM

Les quatre manifestes communs sont conservés dans `results/experiments-20261115/manifests/`. Les copier dans un NOUVEAU dossier `runs/ETUDE/manifests/`, puis lancer `python tools/run_common_study.py --study runs/ETUDE --accelerator gpu` sur Colab. Sur CPU/Mac, remplacer `gpu` par `auto`. Les configurations et critères de sélection sont décrits dans `rapport/EXPERIENCES.md`. Les sorties terminées sont réutilisées ; un run incomplet est signalé sans écrasement.

Pour Qwen : installer `python -m pip install -e '.[vlm]'`, disposer d'un GPU compatible et suivre la section VLM du notebook. Commande : `python -m firelab vlm --source EXTRAIT_VIDEO --output runs/nouveau-vlm --max-new-tokens 768`. Le premier lancement télécharge les poids Qwen. L'exécution de référence est en FP16 sur T4 ; les versions, paramètres, prompt et descriptions sont dans `results/vlm/complet_768/`. Les trois extraits utilisés sont dans l'archive locale `defi1-videos-vlm.zip` située à côté du projet.

## Remise et vérifications

Rapport de Théau Pauwels et Alexis Michel pour le 28 novembre 2026 sur Moodle. Joindre le rapport, le code, ce manuel, les poids et les données ou leurs accès, ainsi que les vidéos annotées. Les modèles et vidéos sont exclus de Git en raison de leur taille ; le dépôt conserve leurs résultats légers et leur provenance. Les données sont téléchargeables avec les URL publiques du cours enregistrées dans `firelab/data.py`.

Tests : `python -m unittest discover -s tests -v`. Les versions de l'exécution Colab sont dans `results/experiments-20261115/pip-freeze.txt` ; la provenance locale et les vérifications sont dans `rapport/validation.json`.
