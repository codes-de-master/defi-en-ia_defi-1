#!/usr/bin/env python3
"""Exécute les comparaisons sur des manifestes communs, sans sélectionner sur le test.

Exemple : python tools/run_common_study.py --study runs/experiments-20261115
Les quatre manifestes doivent se trouver dans STUDY/manifests/.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from firelab.data import save_json
from firelab.learning import DEFAULTS


def rank(path):
    summary = json.loads((path / 'summary.json').read_text())
    val = summary['validation']
    return (-sum(m['f1'] for m in val['per_class'].values()) / 3, val['loss'])


def run_study(study, accelerator='auto', stages=('bases', 'architectures', 'optimization')):
    study = Path(study).resolve()
    manifests = study / 'manifests'
    loaded = [json.loads((manifests / f'manifest-{b}.json').read_text()) for b in 'ABCD']
    assert len({m['validation_id'] for m in loaded}) == 1, 'Validations différentes'
    assert all([r for r in m['rows'] if r['split'] == 'val'] ==
               [r for r in loaded[0]['rows'] if r['split'] == 'val'] for m in loaded)

    def execute(base, model, stage, tag, **overrides):
        output = study / stage / tag
        if (output / 'summary.json').exists():
            return output
        if output.exists():
            raise FileExistsError(f'Run incomplet à examiner : {output}')
        config = dict(DEFAULTS, model=model, accelerator=accelerator)
        config.update(overrides)
        cfg_path = study / f'config-{tag}.json'
        save_json(cfg_path, config)
        print('DEBUT', stage, tag, flush=True)
        with (study / f'{tag}.log').open('w') as log:
            task = subprocess.run([sys.executable, '-m', 'firelab', 'train', '--config', str(cfg_path),
                    '--manifest', str(manifests / f'manifest-{base}.json'), '--run', str(output)],
                    stdout=log, stderr=subprocess.STDOUT)
        if task.returncode:
            raise RuntimeError(f'{tag} : consulter {study / (tag + ".log")}')
        print('TERMINE', tag, rank(output), flush=True)
        return output

    def select(candidates, destination, **metadata):
        selected = min(candidates, key=rank)
        save_json(study / destination, dict(metadata, selected_run=str(selected),
            validation_id=loaded[0]['validation_id'],
            rule='macro-F1 décroissant puis perte croissante ; checkpoint par val_loss',
            ranking=[{'run': str(p), 'macro_f1': -rank(p)[0], 'loss': rank(p)[1]}
                     for p in sorted(candidates, key=rank)]))
        return selected

    bases = [study / 'bases' / f'resnet18-{b}' for b in 'ABCD']
    if 'bases' in stages:
        bases = [execute(b, 'resnet18', 'bases', f'resnet18-{b}') for b in 'ABCD']
    best_base_run = select(bases, 'base-selection.json')
    base = best_base_run.name[-1]
    architectures = [best_base_run]
    for architecture in ['vgg16', 'efficientnet_v2_s', 'vit_b_16', 'convnextv2_tiny']:
        path = study / 'architectures' / f'{architecture}-{base}'
        if 'architectures' in stages:
            path = execute(base, architecture, 'architectures', path.name)
        architectures.append(path)
    if not all((p / 'summary.json').exists() for p in architectures):
        return best_base_run
    winner = select(architectures, 'architecture-selection.json', base=base)
    model = json.loads((winner / 'summary.json').read_text())['model']
    candidates = [winner]
    if 'optimization' in stages:
        for tag, overrides in [('lr-low', {'lr': 0.0001}), ('lr-high', {'lr': 0.003}),
                               ('finetune', {'lr': 0.00001, 'freeze_backbone': False, 'batch_size': 8})]:
            candidates.append(execute(base, model, 'optimization', f'{model}-{tag}', **overrides))
        winner = select(candidates, 'final-selection.json', base=base, model=model)
    return winner


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', required=True)
    parser.add_argument('--accelerator', default='auto')
    parser.add_argument('--stages', nargs='+', choices=['bases', 'architectures', 'optimization'],
                        default=['bases', 'architectures', 'optimization'])
    args = parser.parse_args()
    print(run_study(args.study, args.accelerator, args.stages))
