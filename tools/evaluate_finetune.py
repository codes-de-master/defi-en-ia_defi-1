"""Compare a fine-tune and horizontal flips against the submitted ensemble."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from firelab.data import EXTENSIONS, load_manifest, row_path, sha256
from firelab.learning import load_artifact, open_rgb, preprocessing
from tools.ensemble_submission import CLASSES, ROOT, STUDY, WEIGHTS, aligned_predictions, metrics, write_csv, write_json


@torch.inference_mode()
def predict(path, images, device, flip=False):
    model, artifact = load_artifact(path, device)
    transform = preprocessing(artifact['preprocessing'])
    batches = []
    for offset in range(0, len(images), 8):
        x = torch.stack([transform(open_rgb(p)) for p in images[offset:offset + 8]])
        x = x.to(next(model.parameters()).device)
        if flip:
            x = x.flip((-1,))
        batches.append(model(x).softmax(1).cpu().numpy())
    return np.concatenate(batches).astype(np.float64)


def evaluate(run, output, device, export):
    incumbent = Path('results/ensemble-20261127')
    original = json.loads((incumbent / 'selection.json').read_text())
    names = original['members']
    convnext_index = names.index('convnextv2_tiny-A')
    count = len(names)
    if original['weights'] != [1 / count] * count:
        raise ValueError('Expected an incumbent with equal model weights.')
    sources = original['validation_sources']
    validation_paths = [ROOT / sources[name]['path'] for name in names]
    weight_paths = [WEIGHTS / path.relative_to(STUDY).parents[1] / 'model.pth' for path in validation_paths]
    for path, expected in zip(weight_paths, original['model_sha256'], strict=True):
        if sha256(path) != expected:
            raise ValueError(f'Weights differ from the submitted model: {path}')

    for name, path in zip(names, validation_paths, strict=True):
        if sha256(path) != sources[name]['sha256']:
            raise ValueError(f'Archived predictions changed: {path}')
    keys, y, probabilities = aligned_predictions(validation_paths)
    manifest = load_manifest(STUDY / 'manifests/manifest-A.json')
    rows = sorted((r for r in manifest['rows'] if r['split'] == 'val'), key=lambda row: row['path'])
    if [row['path'] for row in rows] != keys or [CLASSES[i] for i in y] != [row['label'] for row in rows]:
        raise ValueError('Validation manifest does not match the archived predictions.')
    images = [row_path(manifest, row) for row in rows]
    reference = np.mean(probabilities, axis=0)
    ref_metrics = metrics(y, reference)
    flipped = [predict(path, images, device, flip=True) for path in weight_paths]
    reference_tta = (reference + np.mean(flipped, axis=0)) / 2
    candidates = {'incumbent': reference, 'incumbent_flip': reference_tta}

    if run:
        trained_manifest = load_manifest(run / 'manifest.json')
        if [r for r in trained_manifest['rows'] if r['split'] == 'val'] != [r for r in manifest['rows'] if r['split'] == 'val']:
            raise ValueError('Fine-tune validation differs from the incumbent.')
        fine_keys, fine_y, (_, fine) = aligned_predictions([incumbent / 'validation-predictions.csv', run / 'validation/predictions.csv'])
        if fine_keys != keys or not np.array_equal(fine_y, y):
            raise ValueError('Fine-tune predictions are not aligned with the validation manifest.')
        fine_path = run / 'model.pth'
        fine_flip = predict(fine_path, images, device, flip=True)
        candidates['finetuned_single'] = fine
        candidates['finetuned_single_flip'] = (fine + fine_flip) / 2
        candidates['replace_convnext'] = reference + (fine - probabilities[convnext_index]) / count
        candidates['add_finetuned'] = (count * reference + fine) / (count + 1)
        candidates['add_finetuned_flip'] = (count * reference_tta + (fine + fine_flip) / 2) / (count + 1)

    comparison = {name: metrics(y, p) for name, p in candidates.items()}
    # Require an actual improvement on this small validation set before proposing a new entry.
    eligible = [name for name, result in comparison.items()
                if result['accuracy'] > ref_metrics['accuracy'] and result['macro_f1'] > ref_metrics['macro_f1']]
    selected = min(eligible, key=lambda name: (-comparison[name]['macro_f1'], comparison[name]['loss'])) if eligible else 'incumbent'
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'comparison.json', {'validation_images': len(keys), 'selected': selected, 'metrics': comparison})
    for name, p in candidates.items():
        write_csv(output / f'{name}-validation.csv', keys, p, y)
    print(json.dumps({'selected': selected, 'validation': {name: {k: result[k] for k in ['accuracy', 'macro_f1', 'loss']} for name, result in comparison.items()}}, indent=2), flush=True)

    if not export or selected == 'incumbent':
        return
    challenge = sorted(p for p in Path('data/raw/kaggle/test').rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    ids = [image.stem for image in challenge]
    with (incumbent / 'challenge-probabilities.csv').open(newline='') as stream:
        original_predictions = list(csv.DictReader(stream))
    if len(set(ids)) != 400 or ids != [row['id'] for row in original_predictions]:
        raise ValueError('Challenge images differ from the submitted CSV.')
    expected_images = json.loads((incumbent / 'inference-verification.json').read_text())['challenge_image_hashes']
    if {str(path): sha256(path) for path in challenge} != expected_images:
        raise ValueError('Challenge image content changed.')
    p = np.array([[float(row['p_' + label]) for label in CLASSES] for row in original_predictions])
    if selected in {'incumbent_flip', 'add_finetuned_flip'}:
        p = (p + np.mean([predict(path, challenge, device, flip=True) for path in weight_paths], axis=0)) / 2
    if selected != 'incumbent_flip':
        new = predict(fine_path, challenge, device)
        if selected.startswith('finetuned_single'):
            p = new
            if selected.endswith('_flip'):
                p = (p + predict(fine_path, challenge, device, flip=True)) / 2
        elif selected == 'replace_convnext':
            p += (new - predict(weight_paths[convnext_index], challenge, device)) / count
        else:
            if selected.endswith('_flip'):
                new = (new + predict(fine_path, challenge, device, flip=True)) / 2
            p = (count * p + new) / (count + 1)
    write_csv(output / 'challenge-probabilities.csv', ids, p)
    with (output / 'submission.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'label'])
        writer.writerows(zip(ids, [CLASSES[i] for i in p.argmax(1)], strict=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--export', action='store_true', help='Generate a local CSV only if validation improves.')
    args = parser.parse_args()
    evaluate(args.run, args.output, args.device, args.export)
