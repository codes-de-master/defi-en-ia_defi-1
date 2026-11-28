"""Refit the classifier on training features, with a penalty around the submitted head."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import ImageEnhance
from torch.nn import functional as F

from firelab.data import CLASSES, load_manifest, row_path, save_json, sha256
from firelab.learning import load_artifact, open_rgb, preprocessing, submission
from tools.ensemble_submission import metrics
from tools.interpolate_finetune import lower_detail


@torch.inference_mode()
def extract(model, manifest, split, transform, perturb=lambda image: image):
    rows = [r for r in manifest['rows'] if r['split'] == split]
    device = next(model.parameters()).device
    batches = []
    for offset in range(0, len(rows), 16):
        batch = rows[offset:offset + 16]
        x = torch.stack([transform(perturb(open_rgb(row_path(manifest, row)))) for row in batch]).to(device)
        features = model.forward_head(model.forward_features(x), pre_logits=True)
        batches.append(features.cpu())
    return torch.cat(batches), torch.tensor([CLASSES.index(r['label']) for r in rows])


def refit(features, labels, initial_w, initial_b, strength, weights):
    w = initial_w.clone().requires_grad_()
    b = initial_b.clone().requires_grad_()
    optimizer = torch.optim.LBFGS([w, b], max_iter=40, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(F.linear(features, w, b), labels, weight=weights)
        loss += strength * ((w - initial_w).square().sum() + (b - initial_b).square().sum()) / 2
        loss.backward()
        return loss

    optimizer.step(closure)
    return w.detach(), b.detach()


def score(features_labels, w, b):
    features, labels = features_labels
    return metrics(labels.numpy(), F.linear(features, w, b).softmax(1).numpy())


def run(weights, manifest_path, output, device):
    model, artifact = load_artifact(weights, device)
    manifest = load_manifest(manifest_path)
    if model.__class__.__name__ != 'ConvNeXt' or artifact['manifest_id'] != manifest['id']:
        raise ValueError('Expected a compatible ConvNeXt and its original manifest.')
    output.mkdir(parents=True, exist_ok=False)
    transform = preprocessing(artifact['preprocessing'])
    training_x, training_y = extract(model, manifest, 'train', transform)
    # Inference tensors cannot be saved for backward by the head optimizer.
    training_x, training_y = training_x.clone(), training_y.clone()
    print(f'Extracted {len(training_y)} training features', flush=True)
    validation = {name: extract(model, manifest, 'val', transform, perturb) for name, perturb in {
        'clean': lambda image: image,
        'low_contrast': lambda image: ImageEnhance.Contrast(image).enhance(.65),
        'low_detail': lower_detail,
    }.items()}
    initial_w, initial_b = (p.detach().cpu() for p in (model.head.fc.weight, model.head.fc.bias))

    def assess(w, b):
        val = {name: score(pair, w, b) for name, pair in validation.items()}
        return dict(validation=val, stress_macro_f1=float(np.mean([val[n]['macro_f1'] for n in ('low_contrast', 'low_detail')])))

    reference = dict(name='reference', **assess(initial_w, initial_b))
    candidates = [reference]
    trained = {'reference': (initial_w, initial_b)}
    for strength in (.1, 1., 10.):
        for smoke_weight in (1., 1.25):
            name = f'penalty-{strength}-smoke-{smoke_weight}'
            w, b = refit(training_x, training_y, initial_w, initial_b, strength, torch.tensor([1., 1., smoke_weight]))
            candidates.append(dict(name=name, penalty=strength, smoke_weight=smoke_weight, **assess(w, b)))
            trained[name] = (w, b)
    eligible = [c for c in candidates if c['validation']['clean']['accuracy'] >= reference['validation']['clean']['accuracy']]
    best = max(eligible, key=lambda c: (c['stress_macro_f1'], c['validation']['clean']['macro_f1']))
    save_json(output / 'selection.json', dict(selected=best, candidates=candidates, training_rows=len(training_y),
              parent_sha256=sha256(weights), validation_id=manifest['validation_id'],
              rule='No loss of clean validation accuracy. Maximize mean macro-F1 across two fixed perturbations; evaluate local test after selection.'))
    w, b = trained[best['name']]
    test = extract(model, manifest, 'test', transform)
    base, candidate = score(test, initial_w, initial_b), score(test, w, b)
    promoted = (best['name'] != 'reference' and candidate['accuracy'] > base['accuracy']
                and candidate['per_class']['start_fire']['recall'] >= base['per_class']['start_fire']['recall'])
    save_json(output / 'local-test.json', dict(reference=base, candidate=candidate, promoted=promoted))
    print(f"{best['name']}: local accuracy {base['accuracy']:.4f} → {candidate['accuracy']:.4f}, promoted={promoted}", flush=True)
    if promoted:
        artifact['state_dict']['head.fc.weight'] = w
        artifact['state_dict']['head.fc.bias'] = b
        artifact['head_refit'] = {k: best[k] for k in ('name', 'penalty', 'smoke_weight')}
        path = output / 'model.pth'
        torch.save(artifact, path)
        submission(path, 'data/raw/kaggle/test', output / 'submission.csv', expected=400, device=device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    run(args.weights, args.manifest, args.output, args.device)
