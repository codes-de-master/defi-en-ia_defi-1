# Rapport Défi 1 — Document de travail

Étudiant·es : **à compléter**. Groupe : **à compléter**. Date de remise : **à vérifier sur Moodle**.

Statut : premier parcours de classification et XAI exécuté. Les mesures et les premières interprétations sont dans [RESULTATS.md](RESULTATS.md) et [ANALYSE_XAI.md](ANALYSE_XAI.md). Ce document conserve les rubriques à finaliser. Utiliser ensuite le canevas Word fourni dans `references/` pour la remise officielle.

## 1. Problème et options

Classifier des images en `fire`, `no_fire`, `start_fire`, appliquer le modèle à une vidéo et expliquer ses décisions. Option retenue : descriptions d'extraits forestiers par Qwen3-VL-4B-Instruct. Localisation par boîtes englobantes hors périmètre.

## 2. Données

| Base | Feu | Pas de feu | Début de feu | Scènes/sources | Défauts et diversité |
|---|---:|---:|---:|---|---|
| A / numérotation BD à confirmer | 500 | 500 | 500 | À documenter | Voir audit et planches |
| B / numérotation BD à confirmer | 500 | 500 | 500 | À documenter | 1 000 images communes avec C |
| C / numérotation BD à confirmer | 500 | 500 | 500 | À documenter | 1 000 images communes avec B |
| D / numérotation BD à confirmer | 80 | 1380 | 40 | À documenter | Déséquilibre marqué |

Joindre l'audit, les exemples d'images et le nombre d'images exclues. Décrire erreurs d'annotation, similarités entre bases et déséquilibres. Indiquer les sources vidéo connues et les limites du regroupement visuel.

## 3. Protocole et hyperparamètres

- Manifeste et identifiant : **à compléter** ; train/validation/test : **à compléter**.
- Graine 42 ; validation visée à 20 %, ajustée aux groupes ; test externe gardé séparé.
- Taille et normalisation ImageNet ; augmentations uniquement en entraînement.
- Sélection du meilleur checkpoint par perte de validation ; aucune optimisation sur le test.
- Analyser batch, learning rate, nombre d'époques, optimiseur, régularisation et gel/fine-tuning à partir des expériences sauvegardées.

## 4. Modèles et comparaison

Clarification nécessaire : variantes exactes attendues dans le canevas versus notebook. Ne pas assimiler ConvNeXt V1 à V2, ni EfficientNet B0 à EfficientNetV2-S.

| Run / architecture exacte | Manifeste | Train loss / acc | Val loss / acc | Test loss / acc | Rappel feu / fumée | Taille MB | Temps / matériel |
|---|---|---|---|---|---|---|---|
| Voir les runs terminés dans RESULTATS.md et runs/comparison.csv | Même manifeste small | Voir logs | Voir résultats | ConvNeXt évalué | Voir résultats | Voir résultats | CPU local |

Décrire le fonctionnement du meilleur modèle et le transfert d'apprentissage. Joindre courbes et matrices de confusion. Distinguer résultats mesurés et hypothèses explicatives.

## 5. Challenge en ligne

CSV : `runs/convnext_tiny-small-01/submission.csv` après génération. Score : **non soumis**. Classement/date : **à compléter**. Expliquer les différences éventuelles avec le test local sans réutiliser ce dernier pour régler le modèle.

## 6. Vidéo

Source et indépendance des données : **à compléter**. Lien vidéo annotée : **à compléter**.

| Vidéo | Modèle | FPS source | FPS traitement global | Matériel | Feux/fumées manqués et faux positifs |
|---|---|---:|---:|---|---|
| À exécuter | — | — | — | — | À observer |

Examiner la stabilité temporelle et la capacité mesurée à tenir la cadence source. Ne pas déduire l'accuracy vidéo des scores de confiance ; annoter manuellement un échantillon pour toute mesure quantitative.

## 7. Explicabilité

Insérer des exemples corrects et incorrects de chaque classe disponibles. Pour chacun : vérité terrain, prédiction, score, carte et interprétation. La classe prédite est expliquée. Discuter feu/fumée, contexte, indices parasites, cartes nulles et limites de Grad-CAM.

## 8. Option VLM

Modèle, révision et matériel : **à compléter depuis les sorties**. Prompt fixe et paramètres : joindre `description.json`. Décrire les extraits, l'échantillonnage et les informations perdues par redimensionnement.

| Extrait | Contenu observé | Description générée | Omissions | Hallucinations | Temps génération |
|---|---|---|---|---|---|
| À exécuter | À visionner | — | À évaluer | À évaluer | — |

Comparer les cas sans feu, fumée, flammes et scènes ambiguës. Évaluer manuellement, séparément de la classification.

## 9. Conclusion et reproductibilité

Résultats principaux : **à compléter**. Limites : qualité des labels, indépendance des sources, représentativité des scènes, petits objets, coût de calcul et latence. Travaux futurs à justifier par les observations.

Annexes à joindre : code, notebook, configurations, manifeste, environnement, modèle, figures, manuel et liens de données/vidéos. Vérifier leur accessibilité depuis une nouvelle session.
