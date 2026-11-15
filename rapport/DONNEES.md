# Analyse des données

Les quatre bases contiennent chacune 1 500 images lisibles, sans doublon SHA256 interne. A, B et C comportent 500 images par classe ; D contient 80 `fire`, 1 380 `no_fire` et 40 `start_fire`. Un prédicteur constant `no_fire` atteint ainsi 92 % d'accuracy sur la distribution brute de D, malgré des rappels nuls pour les deux autres classes. La validation commune équilibrée et le macro-F1 permettent d'examiner cette faiblesse.

| Base | Largeur médiane px | Hauteur médiane px | Largeur min–max px | Hauteur min–max px |
|---|---:|---:|---:|---:|
| A | 256 | 228 | 85–640 | 86–506 |
| B | 286 | 250 | 100–640 | 88–640 |
| C | 286 | 250 | 100–640 | 88–640 |
| D | 259 | 250 | 100–640 | 94–640 |
| Test fourni | 300,5 | 194 | 100–4 032 | 100–3 024 |

Les médianes de largeur et hauteur sont calculées séparément ; elles ne décrivent pas nécessairement les dimensions d'une image existante. Les changements de résolution et de format peuvent modifier la visibilité des petites flammes après redimensionnement à 224 × 224.

## Inspection visuelle des planches

Les planches `results/audit-four-bases/*_examples.jpg` montrent les quatre premières images de chaque classe selon l'ordre des chemins. Elles servent à repérer des difficultés, sans constituer un échantillon aléatoire représentatif ni un audit exhaustif des annotations.

- **A** : flammes au sol, interventions humaines et scènes forestières variées. Certains exemples `no_fire` montrent des nuages ou une végétation très sombre. Des images `start_fire` contiennent des voiles proches du brouillard ; leur origine ne peut pas être établie sur l'image seule.
- **B** : feux nocturnes et diurnes ; les quatre exemples `start_fire` de la planche comportent de petits rectangles blancs superposés. Ces marques constituent un indice parasite possible. Leur fréquence dans la base entière n'est pas mesurée et leur utilisation par le réseau n'est pas démontrée par cette seule observation.
- **C** : scènes forestières et panaches dont l'étendue varie. La planche ne suffit pas à conclure à une diversité supérieure à B. B et C partagent exactement 1 000 images, soit les deux tiers de chacune ; ce sont donc des variantes fortement liées.
- **D** : exemples de flammes avec silhouettes humaines, de nuages éclairés, de forêts et de fumées plus ou moins éloignées. Les quelques exemples de feu et fumée ne compensent pas leur rareté statistique dans cette base.

Aucune de ces observations visuelles ne justifie une correction automatique des labels. Les noms `fire`, `no_fire`, `start_fire` restent ceux du dataset. Les mentions « feu » et « fumée » utilisées dans les tableaux sont des raccourcis descriptifs ; le début d'un incendie et son évolution ne sont pas établis par une image isolée.

## Chevauchements et découpage

L'audit retrouve des images identiques entre toutes les paires A–D (voir `RESULTATS.md`). Il ne retrouve aucun SHA256 identique entre ces bases et le test fourni. L'absence d'identité ne prouve pas l'indépendance : des images d'une même séquence peuvent différer légèrement. Le protocole complémentaire regroupe donc globalement les SHA identiques et dHash distants d'au plus quatre bits, puis isole les groupes du test et de la validation.

La similarité dHash reste une heuristique : elle peut réunir des images distinctes et manquer des images d'une même vidéo. Sans identifiants de séquences, la séparation complète des sources n'est pas garantie. La validation de 300 images issues de l'union A–D mesure une généralisation à cette union, avec 100 images par classe. Le test fourni a une distribution différente : 18 feux, 126 scènes sans feu et 82 `start_fire`.

L'influence de chaque base est mesurée à architecture, hyperparamètres et validation identiques dans l'étude ResNet18. Elle ne doit pas être attribuée à la seule balance des classes : le contenu, les indices parasites et les recouvrements changent également entre bases.
