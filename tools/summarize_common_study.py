"""Synthèse factuelle des fichiers de l'étude commune importée."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'results/experiments-20261115'


def read(path):
    return json.loads(path.read_text())


def main():
    selection = read(STUDY / 'final-selection.json')
    protocol = read(STUDY / 'protocol.json')
    lines = ['# Comparaisons sur la validation commune', '',
        f"Validation : 300 images, 100 par classe. Identifiant : `{protocol['validation_id']}`.", '',
        'Les groupes SHA/dHash sont isolés globalement avant toute comparaison. La validation provient de l’union des bases A–D ; elle ne garantit pas une généralisation à une nouvelle source vidéo.', '',
        '| Base | Train feu | Train sans feu | Train fumée |', '|---|---:|---:|---:|']
    for base in 'ABCD':
        counts = protocol['bases'][base]['train_counts']
        lines.append(f"| {base} | {counts['fire']} | {counts['no_fire']} | {counts['start_fire']} |")
    for stage, title in [('bases', 'Influence de la base avec ResNet18'), ('architectures', 'Comparaison des architectures'), ('optimization', 'Recherche limitée des hyperparamètres')]:
        lines += ['', f'## {title}', '', '| Modèle et configuration | Val loss | Accuracy | Macro-F1 | Rappel feu | Rappel fumée | Époque retenue | Durée s |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for path in sorted((STUDY / stage).glob('*/summary.json')):
            s = read(path); v = s['validation']
            macro = sum(m['f1'] for m in v['per_class'].values()) / 3
            lines.append(f"| {path.parent.name} | {v['loss']:.4f} | {v['accuracy']:.2%} | {macro:.2%} | {v['per_class']['fire']['recall']:.2%} | {v['per_class']['start_fire']['recall']:.2%} | {s['best_epoch'] + 1} | {s['training_seconds']:.1f} |")
    lines += ['', '## Sélection et test final', '',
        f"Base sélectionnée : **{selection['base']}**. Architecture sélectionnée : **{selection['model']}**.",
        f"Run retenu : `{Path(selection['selected_run']).name}`. Règle : {selection.get('rule', protocol['selection'])}", '']
    t = read(STUDY / 'final/test/metrics.json')
    lines += [f"Test fourni : accuracy **{t['accuracy']:.2%}**, macro-F1 **{t['macro_f1']:.2%}**, perte **{t['loss']:.4f}**, sur {t['n']} images.", '',
        '| Classe | Précision | Rappel | F1 | Effectif |', '|---|---:|---:|---:|---:|']
    for label, m in t['per_class'].items():
        lines.append(f"| {label} | {m['precision']:.2%} | {m['recall']:.2%} | {m['f1']:.2%} | {m['support']} |")
    lines += ['', 'Le test avait déjà été consulté pour le prototype sur la petite base. Les réglages de cette étude sont choisis sur validation et la sélection est sauvegardée avant l’évaluation finale, mais ce test ne constitue plus une estimation entièrement aveugle.', '',
        'Les temps d’entraînement sont mesurés sur Tesla T4 dans Colab et comprennent la validation et les sauvegardes de checkpoints. Les temps de forward excluent lecture et prétraitement ; ils ne sont pas des FPS vidéo.', '',
        'Les comparaisons utilisent une graine unique et une recherche limitée. Le fine-tuning complet change également le learning rate et le batch ; son effet ne peut pas être attribué au seul dégel. L’optimiseur et le dropout ne font pas l’objet d’une ablation contrôlée.', '',
        'Les prétraitements communs utilisent 224 × 224 pixels avec normalisation ImageNet. La recette officielle EfficientNetV2-S recommande une évaluation à 384 × 384 ; le choix commun de 224 × 224 facilite la comparaison de calcul mais peut sous-estimer cette variante. Les recettes de préentraînement diffèrent entre architectures.', '',
        'La qualité réelle des annotations et l’indépendance des vidéos sources restent des limites. Le dHash est une heuristique de regroupement et peut laisser des images proches dans des groupes distincts.', '']
    target = ROOT / 'rapport/COMPARAISONS.md'
    target.write_text('\n'.join(lines), encoding='utf-8')
    print(target)


if __name__ == '__main__':
    main()
