"""Select a weight interpolation on clean and perturbed validation images."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

from firelab.data import CLASSES, load_manifest, row_path, save_json, sha256
from firelab.learning import build_model, choose_device, open_rgb, preprocessing, submission
from tools.ensemble_submission import metrics


def inputs(manifest, split, spec, perturbations):
    rows = [row for row in manifest['rows'] if row['split'] == split]
    transform = preprocessing(spec)
    views = {name: [] for name in perturbations}
    for row in rows:
        image = open_rgb(row_path(manifest, row))
        for name, perturb in perturbations.items():
            views[name].append(transform(perturb(image)))
    return {name: torch.stack(items) for name, items in views.items()}, np.array([CLASSES.index(row['label']) for row in rows])


def lower_detail(image):
    size = tuple(max(1, side // 3) for side in image.size)
    return image.resize(size, Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(0.6))


def interpolate(first, other, ratio):
    if first.keys() != other.keys():
        raise ValueError('Incompatible state dictionaries')
    return {key: value.lerp(other[key], ratio) if value.is_floating_point() else value for key, value in first.items()}


@torch.inference_mode()
def logits(model, images, device):
    return torch.cat([model(batch.to(device)).cpu() for batch in images.split(8)])


def scores(raw, targets, bias):
    adjusted = raw.clone()
    adjusted[:, CLASSES.index('start_fire')] += bias
    return metrics(targets, adjusted.softmax(1).numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--base', type=Path, default=Path('runs/union-finetune-epoch1-snapshot/model.pth'))
    parser.add_argument('--other', type=Path, default=Path('runs/union-finetune-epoch2-snapshot/model.pth'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    path_a, path_b = args.base, args.other
    path_initial = Path('runs/defi1-convnextv2-tiny-A-selected.pth')
    artifacts = [torch.load(path, map_location='cpu', weights_only=True) for path in (path_a, path_b, path_initial)]
    first, second, initial = artifacts
    manifest = load_manifest(path_a.parent / 'manifest.json')
    if any(a['model_name'] != first['model_name'] or a['classes'] != CLASSES or a['preprocessing'] != first['preprocessing'] for a in artifacts):
        raise ValueError('Checkpoint architectures, classes or preprocessing differ')
    train_hashes = {row['sha256'] for row in manifest['rows'] if row['split'] == 'train'}
    if {first['manifest_id'], second['manifest_id']} != {manifest['id']} or any(not set(a['trained_sha256']) <= train_hashes for a in artifacts):
        raise ValueError('Checkpoint provenance is incompatible with the training set')
    torch.set_num_threads(2)
    device = choose_device(args.device)
    model = build_model(first['model_name']).to(device).eval()
    views, y = inputs(manifest, 'val', first['preprocessing'], {
        'clean': lambda image: image,
        'low_contrast': lambda image: ImageEnhance.Contrast(image).enhance(0.65),
        'low_detail': lower_detail,
    })
    configurations = [('base', first, 0.), ('blend_other_25', second, .25),
                      ('blend_other_50', second, .50), ('blend_initial_20', initial, .20)]
    candidates = []
    for name, other, ratio in configurations:
        model.load_state_dict(interpolate(first['state_dict'], other['state_dict'], ratio))
        outputs = {view: logits(model, images, device) for view, images in views.items()}
        for bias in (0., .15, .30):
            report = {view: scores(raw, y, bias) for view, raw in outputs.items()}
            robust = float(np.mean([report[v]['macro_f1'] for v in ('low_contrast', 'low_detail')]))
            candidates.append(dict(model=name, ratio=ratio, start_fire_bias=bias, metrics=report, stress_macro_f1=robust))
        print(f'{name} evaluated', flush=True)
    baseline = candidates[0]
    eligible = [c for c in candidates if c['metrics']['clean']['accuracy'] >= baseline['metrics']['clean']['accuracy']]
    chosen = max(eligible, key=lambda c: (c['stress_macro_f1'], c['metrics']['clean']['macro_f1'], -c['start_fire_bias']))
    record = dict(validation=manifest['validation_id'], selected=chosen, candidates=candidates,
                  rule='Require no loss in clean validation accuracy. Maximize mean macro-F1 over fixed contrast and detail perturbations. Local test is checked afterwards.',
                  parent_sha256={str(path): sha256(path) for path in (path_a, path_b, path_initial)})
    save_json(args.output / 'comparison.json', record)

    test, test_y = inputs(manifest, 'test', first['preprocessing'], {'clean': lambda image: image})
    del views
    model.load_state_dict(first['state_dict'])
    reference = scores(logits(model, test['clean'], device), test_y, 0.)
    other = next(a for name, a, _ in configurations if name == chosen['model'])
    state = interpolate(first['state_dict'], other['state_dict'], chosen['ratio'])
    state['head.fc.bias'][CLASSES.index('start_fire')] += chosen['start_fire_bias']
    model.load_state_dict(state)
    measured = scores(logits(model, test['clean'], device), test_y, 0.)
    promoted = (chosen is not baseline and measured['accuracy'] >= reference['accuracy']
                and measured['per_class']['start_fire']['recall'] >= reference['per_class']['start_fire']['recall']
                and (measured['accuracy'] > reference['accuracy'] or measured['per_class']['start_fire']['recall'] > reference['per_class']['start_fire']['recall']))
    save_json(args.output / 'local-test.json', dict(reference=reference, candidate=measured, promoted=promoted))
    print(f"Selected {chosen['model']}, bias {chosen['start_fire_bias']}. Local accuracy {reference['accuracy']:.4f} → {measured['accuracy']:.4f}. Promoted: {promoted}", flush=True)
    if promoted:
        path = args.output / 'model.pth'
        torch.save(dict(first, state_dict=state, weight_interpolation=chosen), path)
        submission(path, 'data/raw/kaggle/test', args.output / 'submission.csv', expected=400, device=args.device)


if __name__ == '__main__':
    main()
