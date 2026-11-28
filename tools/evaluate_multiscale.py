"""Select a resolution recipe on validation and measure it on the local test."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import ImageEnhance

from firelab.data import CLASSES, EXTENSIONS, load_manifest, row_path, save_json, sha256
from firelab.learning import load_artifact, open_rgb, preprocessing
from tools.ensemble_submission import metrics
from tools.interpolate_finetune import lower_detail


@torch.inference_mode()
def predict(model, spec, paths, size, perturb=lambda image: image):
    transform = preprocessing(dict(spec, img_size=size))
    device = next(model.parameters()).device
    batches = []
    for index in range(0, len(paths), 8):
        tensors = [transform(perturb(open_rgb(path))) for path in paths[index:index + 8]]
        batches.append(model(torch.stack(tensors).to(device)).softmax(1).cpu().numpy())
    return np.concatenate(batches).astype(np.float64)


def run(weights, manifest_path, output, device):
    model, artifact = load_artifact(weights, device)
    manifest = load_manifest(manifest_path)
    if artifact['manifest_id'] != manifest['id']:
        raise ValueError('Manifest does not match model.')
    output.mkdir(parents=True, exist_ok=False)
    spec = artifact['preprocessing']
    recipes = [(224,), (288,), (352,), (224, 288), (224, 352), (224, 288, 352)]
    views = {'clean': lambda image: image, 'low_contrast': lambda image: ImageEnhance.Contrast(image).enhance(.65),
             'low_detail': lower_detail}

    def split_data(split):
        rows = [r for r in manifest['rows'] if r['split'] == split]
        return [row_path(manifest, r) for r in rows], np.array([CLASSES.index(r['label']) for r in rows])

    paths, labels = split_data('val')
    predictions = {view: {} for view in views}
    for size in (224, 288, 352):
        for view, perturb in views.items():
            predictions[view][size] = predict(model, spec, paths, size, perturb)
        print(f'{size}px completed on validation', flush=True)
    candidates = []
    for recipe in recipes:
        results = {view: metrics(labels, np.mean([predictions[view][size] for size in recipe], axis=0)) for view in views}
        stress_score = float(np.mean([results[v]['macro_f1'] for v in ('low_contrast', 'low_detail')]))
        candidates.append(dict(resolutions=recipe, stress_macro_f1=stress_score, validation=results))
    reference = candidates[0]
    eligible = [c for c in candidates if c['validation']['clean']['accuracy'] >= reference['validation']['clean']['accuracy']]
    best = max(eligible, key=lambda c: (c['stress_macro_f1'], c['validation']['clean']['macro_f1'], -len(c['resolutions'])))
    recipe = best['resolutions']
    save_json(output / 'selection.json', dict(checkpoint=str(weights), checkpoint_sha256=sha256(weights),
              validation_id=manifest['validation_id'], selected=best, candidates=candidates,
              rule='Clean validation accuracy must match or beat 224px. Maximize mean macro-F1 across fixed contrast and detail perturbations.'))
    paths, labels = split_data('test')
    test = {size: predict(model, spec, paths, size) for size in {224, *recipe}}
    base, candidate = metrics(labels, test[224]), metrics(labels, np.mean([test[size] for size in recipe], axis=0))
    promoted = (recipe != (224,) and candidate['accuracy'] > base['accuracy']
                and candidate['per_class']['start_fire']['recall'] >= base['per_class']['start_fire']['recall'])
    save_json(output / 'local-test.json', dict(reference=base, candidate=candidate, promoted=promoted))
    print(json.dumps(dict(resolutions=recipe, baseline=base['accuracy'], accuracy=candidate['accuracy'], promoted=promoted)), flush=True)
    if not promoted:
        return
    challenge = sorted(p for p in Path('data/raw/kaggle/test').rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    expected = json.loads(Path('results/ensemble-20261127/inference-verification.json').read_text())['challenge_image_hashes']
    if {str(path): sha256(path) for path in challenge} != expected or len({p.stem for p in challenge}) != 400:
        raise ValueError('Challenge inputs differ from the original submission.')
    probabilities = np.mean([predict(model, spec, challenge, size) for size in recipe], axis=0)
    with (output / 'submission.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'label'])
        writer.writerows((path.stem, CLASSES[p.argmax()]) for path, p in zip(challenge, probabilities, strict=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    run(args.weights, args.manifest, args.output, args.device)
