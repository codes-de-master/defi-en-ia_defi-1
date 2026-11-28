"""Fine-tune ConvNeXt V2 on the union A–D using the existing grouped holdouts."""
import argparse
import json
from collections import Counter
from pathlib import Path

from firelab.data import digest, load_manifest
from firelab.learning import DEFAULTS, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--accelerator', default='auto')
    parser.add_argument('--epochs', type=int, default=5)
    args = parser.parse_args()
    if args.run.exists():
        parser.error('Use a new run directory.')
    study = Path('results/experiments-20261115/manifests')
    manifests = [load_manifest(study / f'manifest-{base}.json') for base in 'ABCD']
    reference = manifests[0]
    held_out = [row for row in reference['rows'] if row['split'] in {'val', 'test'}]
    held_out_groups = {row['group'] for row in held_out}
    train_rows = {}
    for manifest in manifests:
        if (manifest['roots'] != reference['roots'] or manifest['validation_id'] != reference['validation_id']
                or [row for row in manifest['rows'] if row['split'] in {'val', 'test'}] != held_out):
            raise ValueError('The original holdouts differ between bases.')
        for row in manifest['rows']:
            if row['split'] != 'train':
                continue
            if row['group'] in held_out_groups:
                raise ValueError('Training group overlaps the holdout.')
            previous = train_rows.setdefault(row['sha256'], row)
            if previous['label'] != row['label']:
                raise ValueError('Conflicting labels for an identical image.')

    manifest = {key: value for key, value in reference.items() if key != 'id'}
    manifest['rows'] = list(train_rows.values()) + held_out
    manifest['base'] = 'union-ABCD'
    manifest['train_counts'] = dict(Counter(row['label'] for row in train_rows.values()))
    manifest['source_manifest_ids'] = [source['id'] for source in manifests]
    manifest['id'] = digest({key: value for key, value in manifest.items() if key not in {'roots', 'groups_csv'}})
    args.run.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = args.run.with_suffix('.manifest.json')
    with manifest_path.open('x') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(f"Training examples: {manifest['train_counts']}", flush=True)
    config = dict(DEFAULTS, model='convnextv2_tiny', pretrained=False, freeze_backbone=False,
                  initialize_from='runs/defi1-convnextv2-tiny-A-selected.pth',
                  accelerator=args.accelerator, epochs=args.epochs, lr=1e-5, batch_size=8,
                  num_workers=0, patience=2)
    train(config, args.run, manifest_path)


if __name__ == '__main__':
    main()
