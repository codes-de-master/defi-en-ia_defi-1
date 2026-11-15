# Donner accès à une session Colab

Le notebook peut être exécuté dans l'interface Colab par l'intermédiaire du navigateur connecté. Le partage du notebook ne partage pas la machine virtuelle ni sa session GPU.

## Connexion du navigateur

1. Dans l'application ChatGPT/Codex sur ordinateur, ouvrir **Paramètres → Computer Use → Google Chrome** et suivre l'installation de l'extension officielle. Vérifier que Chrome affiche **Manage / Gérer**.
2. Ouvrir Colab dans le profil Chrome où l'extension est installée et se connecter à Google.
3. Ouvrir le notebook `notebooks/01_Defi1_Colab.ipynb`, puis l'enregistrer dans Drive.
4. Dans Colab, choisir **Exécution → Modifier le type d'exécution → GPU**, puis **Connecter**. Le type de GPU dépend de sa disponibilité.
5. Dans cette conversation, utiliser **@Chrome** ou mentionner directement l'onglet Colab. Autoriser l'accès à ce site lorsque l'application le demande.

L'agent peut alors essayer de piloter les cellules dans l'onglet connecté. Les étapes de connexion Google et les éventuelles validations de compte restent à effectuer par l'étudiant.

## Charger le projet

Le notebook de travail est configuré pour un paquet `defi1-feux-colab.zip` placé à la racine de Mon Drive. Le paquet local peut être régénéré avec `python tools/package_project.py`. Un ancien paquet nommé `defi1-feux.zip` est également accepté.

Les vidéos complètes peuvent être copiées dans `defi1-feux/data/videos/` sur Drive. Pour le VLM, l'archive préparée `defi1-videos-vlm.zip` contient trois extraits courts ; l'importer dans la session avec le panneau Fichiers. La cellule VLM du notebook extrait l'archive dans `data/vlm_inputs/` et traite les trois fichiers. Les résultats doivent être sauvegardés sur Drive avant de quitter la session.

Une exécution réelle sur Tesla T4 est maintenant conservée dans `results/vlm/`, avec son analyse dans `rapport/VLM.md` et une archive brute locale dans `runs/`.

## Si la connexion du navigateur ne fonctionne pas

L'étudiant peut lancer les cellules préparées, puis fournir le notebook avec ses sorties et les fichiers générés. Cette méthode permet de poursuivre sans connexion directe au runtime.

Références : [extension officielle et configuration Chrome](https://learn.chatgpt.com/docs/chrome-extension), [partage et fonctionnement des runtimes Colab](https://research.google.com/colaboratory/faq.html).
