"""Validation commune aux bases A–D, isolée par groupes visuels globaux."""
from collections import Counter, defaultdict
from pathlib import Path
import random

from .data import CLASSES, cluster, digest, save_json


def common_manifests(rows, roots, output, target=100, seed=42, threshold=4):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    rows = [dict(r) for r in rows]
    labels = defaultdict(set)
    for r in rows:
        labels[r['sha256']].add(r['label'])
    if any(len(v) > 1 for v in labels.values()):
        raise ValueError('Annotations contradictoires pour une image identique')
    buckets = defaultdict(list)
    for group, row in zip(cluster(rows, threshold), rows):
        row['group'] = group
        buckets[group].append(row)
    test_groups = {r['group'] for r in rows if r['root'] == 'test'}
    eligible = {g: b for g, b in buckets.items() if g not in test_groups}
    unique = {g: list({r['sha256']: r for r in reversed(b)}.values()) for g, b in eligible.items()}
    counts = {g: Counter(r['label'] for r in b) for g, b in unique.items()}
    totals = Counter((r['root'], r['label']) for b in eligible.values() for r in b)
    removed = {g: Counter((r['root'], r['label']) for r in b) for g, b in eligible.items()}
    rng, best = random.Random(seed), None
    for _ in range(250):
        order = list(eligible)
        rng.shuffle(order)
        selected, n, used = set(), Counter(), Counter()
        for g in order:
            proposed = n + counts[g]
            score = lambda c: sum((c[label] - target) ** 2 for label in CLASSES)
            if score(proposed) >= score(n):
                continue
            if any(used[k] + v > totals[k] // 2 for k, v in removed[g].items()):
                continue
            selected.add(g)
            n.update(counts[g])
            used.update(removed[g])
        candidate = (score(n), selected, n)
        if best is None or candidate[0] < best[0]:
            best = candidate
    _, selected, val_counts = best
    if any(val_counts[c] < target // 2 for c in CLASSES):
        raise ValueError('Validation insuffisante : réduire la cible ou examiner les groupes')
    val = [dict(r, split='val') for g in sorted(selected) for r in unique[g]]
    val.sort(key=lambda r: (r['label'], r['sha256']))
    validation_id = digest(val)
    test = [dict(r, split='test') for r in rows if r['root'] == 'test']
    summary = {'validation_id': validation_id, 'validation_counts': dict(val_counts),
               'seed': seed, 'target_per_class': target, 'dhash_threshold': threshold,
               'selection': 'Meilleur checkpoint par val_loss ; comparaison par macro-F1 puis val_loss.',
               'limitations': 'dHash ne garantit pas la séparation des vidéos sources inconnues.', 'bases': {}}
    for name in 'ABCD':
        train = {r['sha256']: dict(r, split='train') for r in rows
                 if r['root'] == name and r['group'] not in selected | test_groups}
        training = sorted(train.values(), key=lambda r: r['path'])
        assert not {r['group'] for r in training} & {r['group'] for r in val + test}
        body = {'version': 1, 'classes': CLASSES, 'seed': seed, 'dhash_threshold': threshold,
                'roots': {k: str(Path(v).resolve()) for k, v in roots.items()},
                'rows': training + val + test, 'validation_id': validation_id,
                'base': name, 'protocol': summary['selection']}
        body['id'] = digest({k: v for k, v in body.items() if k != 'roots'})
        save_json(output / f'manifest-{name}.json', body)
        summary['bases'][name] = {'train_counts': dict(Counter(r['label'] for r in training)),
                                  'manifest_id': body['id']}
    save_json(output / 'protocol.json', summary)
    return summary
