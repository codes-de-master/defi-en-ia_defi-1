"""Génère une synthèse factuelle à partir des audits et runs déjà terminés."""

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    report = ROOT / "rapport/RESULTATS.md"
    lines = ["# Résultats effectivement obtenus", "",
             "Ces résultats proviennent des fichiers d'audit et des runs terminés. Les parties sans sortie restent à réaliser.", ""]
    audit_path = ROOT / "data/audit-four-bases/audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        lines += ["## Audit des bases", "", "| Base | Feu | Pas de feu | Fumée | Illisibles |", "|---|---:|---:|---:|---:|"]
        for name, base in audit["bases"].items():
            c = base["counts"]
            lines.append(f"| {name} | {c['fire']} | {c['no_fire']} | {c['start_fire']} | {len(base['invalid'])} |")
        lines += ["", "Les bases A, B et C sont équilibrées en effectifs. La base D contient 92 % d'images sans feu : un classifieur constant « no_fire » y obtiendrait 92 % d'accuracy sans détecter de feu ni de fumée. Cette observation impose d'examiner les rappels par classe et les changements de distribution.", ""]
        records = json.loads((audit_path.parent / "inventory.json").read_text())
        hashes, labels = defaultdict(set), defaultdict(set)
        for r in records:
            hashes[r["root"]].add(r["sha256"])
            labels[r["sha256"]].add(r["label"])
        lines += ["### Images exactement communes", "", "Chevauchements de SHA-256 uniques ; cela ne compte pas toutes les images visuellement proches.", "",
                  "| Bases | Images identiques |", "|---|---:|"]
        for a, b in combinations(sorted(hashes), 2):
            lines.append(f"| {a} / {b} | {len(hashes[a] & hashes[b])} |")
        lines += ["", f"Groupes de similarités dHash/SHA : {len(audit['duplicate_or_similar_groups'])}. Hashes portant des labels contradictoires entre bases : {sum(len(v) > 1 for v in labels.values())}.",
                  "Les groupes dHash doivent être examinés visuellement. La balance des classes ne suffit pas à établir la qualité des annotations ou l'indépendance des scènes.", ""]
    manifest_path = ROOT / "data/manifest-small.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        lines += ["## Découpage de la petite base", "", f"Identifiant : `{m['id']}`.", "",
                  "| Ensemble | Feu | Pas de feu | Fumée | Total |", "|---|---:|---:|---:|---:|"]
        for split in ["train", "val", "test"]:
            counts = Counter(r["label"] for r in m["rows"] if r["split"] == split)
            lines.append(f"| {split} | {counts['fire']} | {counts['no_fire']} | {counts['start_fire']} | {sum(counts.values())} |")
        lines += ["", f"Images d'entraînement exclues pour proximité avec le test : {len(m['excluded'])}.",
                  "Les groupes vidéo d'origine ne sont pas disponibles : l'absence de fuite entre séquences n'est pas démontrée.", ""]
    summaries = []
    for path in sorted((ROOT / "runs").glob("*/summary.json")):
        summaries.append((path.parent, json.loads(path.read_text())))
    if summaries:
        lines += ["## Première comparaison sur la petite base", "",
                  "Backbones ImageNet gelés ; seules les têtes sont entraînées. Même manifeste, graine, optimiseur et budget maximal de dix époques. Les temps proviennent de CPU locaux ; les deux modèles de comparaison ont pu s'exécuter simultanément, donc les durées d'entraînement ne sont pas un benchmark contrôlé.", "",
                  "| Architecture | Validation loss | Validation accuracy | Modèle MB | Entraînement s |", "|---|---:|---:|---:|---:|"]
        for run, s in summaries:
            lines.append(f"| {s['model']} | {s['validation']['loss']:.4f} | {s['validation']['accuracy']:.1%} | {s['model_mb']:.1f} | {s['training_seconds']:.1f} |")
        lines += ["", "La validation comporte seulement vingt images. Ce premier essai sert de référence et ne remplace pas l'étude des bases ni des hyperparamètres. ConvNeXt Tiny implémenté ici est V1 ; les variantes attendues dans le canevas restent à confirmer.", ""]
        for run, s in summaries:
            test_path = run / "test/metrics.json"
            if not test_path.exists():
                continue
            t = json.loads(test_path.read_text())
            lines += [f"## Test final du modèle {s['model']}", "", f"Accuracy : {t['accuracy']:.2%} sur {t['n']} images. Perte : {t['loss']:.4f}.", "",
                      "| Classe | Précision | Rappel | F1 | Effectif |", "|---|---:|---:|---:|---:|"]
            for label, scores in t["per_class"].items():
                lines.append(f"| {label} | {scores['precision']:.2%} | {scores['recall']:.2%} | {scores['f1']:.2%} | {scores['support']} |")
            lines += ["", "Le test est consulté après la sélection sur validation. Aucun réglage supplémentaire ne doit être justifié par ce résultat.", ""]
            xai = run / "xai/xai.json"
            if xai.exists():
                x = json.loads(xai.read_text())
                lines += [f"Cartes Grad-CAM produites : {len(x['examples'])}, dont {sum(r['empty_heatmap'] for r in x['examples'])} cartes nulles. Voir `ANALYSE_XAI.md` pour une première lecture qualitative.", ""]
            submission_path = run / "submission.csv"
            if submission_path.exists():
                import csv
                with submission_path.open() as f:
                    submitted = list(csv.DictReader(f))
                lines += [f"Fichier de soumission généré : {len(submitted)} lignes, {len({r['id'] for r in submitted})} identifiants uniques. Répartition prédite : {dict(Counter(r['label'] for r in submitted))}. Aucun envoi en ligne réalisé.", ""]
    lines += ["## Parties restant à valider", "",
              "- Variantes d'architectures attendues par l'encadrement ; extension des expériences aux bases A–D et analyse des hyperparamètres.",
              "- Soumission manuelle au challenge et relevé du classement.",
              "- Application à une vidéo forestière choisie par l'étudiant ; mesure et analyse de ses erreurs.",
              "- Exécution Qwen3-VL sur GPU CUDA, puis évaluation humaine des descriptions.",
              "- Informations du groupe et finalisation du rapport officiel.", ""]
    report.parent.mkdir(exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
