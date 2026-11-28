"""Evaluate distinct checkpoint and image-view recipes before exporting Kaggle candidates."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from firelab.data import CLASSES, EXTENSIONS, load_manifest, row_path, save_json, sha256
from firelab.learning import load_artifact, open_rgb, preprocessing
from tools.ensemble_submission import metrics


def view(image, kind):
    if kind == 'mirror':
        return ImageOps.mirror(image)
    if kind == 'pad':
        scale = 224 / max(image.size)
        fitted = image.resize(tuple(max(1, round(n * scale)) for n in image.size), Image.Resampling.BILINEAR)
        return ImageOps.pad(fitted, (224, 224), color=(124, 116, 104))
    if kind == 'zoom':
        w, h = image.size
        return image.crop((int(.06*w), int(.06*h), max(1, round(.94*w)), max(1, round(.94*h))))
    return image


@torch.inference_mode()
def probabilities(model, spec, paths, kind):
    transform = preprocessing(spec)
    device = next(model.parameters()).device
    batches = []
    for i in range(0, len(paths), 16):
        batch = torch.stack([transform(view(open_rgb(p), kind)) for p in paths[i:i+16]])
        batches.append(model(batch.to(device)).softmax(1).cpu().numpy())
    return np.concatenate(batches).astype('float64')


def fit_recipes():
    return {
        'epoch2': {'e2': 1},
        'epoch3-mirror': {'e3': .5, 'mirror': .5},
        'epoch3-aspect': {'e3': .6, 'pad': .4},
        'epoch3-zoom': {'e3': .6, 'zoom': .4},
        'epoch3-views': {'e3': .4, 'mirror': .2, 'pad': .2, 'zoom': .2},
        'epochs1-3-equal': {'e1': .5, 'e3': .5},
        'epochs1-3-e3-heavy': {'e1': .25, 'e3': .75},
        'epochs2-3': {'e2': .35, 'e3': .65},
        'epochs1-2-3': {'e1': .25, 'e2': .25, 'e3': .5},
        'epoch3-vit': {'e3': .7, 'vit': .3},
        'epoch3-views-vit': {'e3': .5, 'mirror': .15, 'pad': .15, 'vit': .2},
        'epochs1-3-vit': {'e1': .2, 'e3': .6, 'vit': .2},
    }


def run(out, device):
    out.mkdir(parents=True, exist_ok=False)
    snapshots = {f'e{i}': Path(f'runs/union-finetune-epoch{i}-snapshot/model.pth') for i in (1,2,3)}
    snapshots['vit'] = Path('runs/modeles-colab-20261115/architectures/vit_b_16-A/model.pth')
    manifest = load_manifest(snapshots['e3'].parent / 'manifest.json')
    val_test = {split: [r for r in manifest['rows'] if r['split']==split] for split in ('val','test')}
    paths = {split: [row_path(manifest,r) for r in rows] for split,rows in val_test.items()}
    y = {split: np.array([CLASSES.index(r['label']) for r in rows]) for split, rows in val_test.items()}
    paths['challenge'] = sorted(p for p in Path('data/raw/kaggle/test').rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    expected = json.loads(Path('results/ensemble-20261127/inference-verification.json').read_text())['challenge_image_hashes']
    ids = [p.stem for p in paths['challenge']]
    if len(ids)!=400 or len(set(ids))!=400 or {str(p):sha256(p) for p in paths['challenge']}!=expected:
        raise ValueError('Challenge inputs do not match the verified archive.')
    cache = {}
    for key, weights in snapshots.items():
        model, artifact = load_artifact(weights, device)
        holdout_hashes = {r['sha256'] for rows in val_test.values() for r in rows}
        if holdout_hashes.intersection(artifact['trained_sha256']):
            raise ValueError(f'{key} has seen a holdout image')
        kinds = [('e3','plain'),('mirror','mirror'),('pad','pad'),('zoom','zoom')] if key=='e3' else [(key,'plain')]
        for name, kind in kinds:
            cache[name]={split:probabilities(model,artifact['preprocessing'],images,kind) for split,images in paths.items()}
            print(f'{name}: inference finished',flush=True)
        del model, artifact

    def blend(weights, split):
        return sum(weight*cache[name][split] for name,weight in weights.items())

    def row(name, weights):
        return dict(name=name, weights=weights, validation=metrics(y['val'],blend(weights,'val')),
                    local_test=metrics(y['test'],blend(weights,'test')))

    baseline = row('epoch3', {'e3':1})
    candidates = [row(name,recipe) for name,recipe in fit_recipes().items()]
    candidates.sort(key=lambda r:(-r['validation']['macro_f1'],r['validation']['loss']))
    existing = set()
    for path in Path('results').rglob('submission.csv'):
        with path.open() as stream:
            old = {r['id']:r['label'] for r in csv.DictReader(stream)}
        if set(ids)==old.keys():
            existing.add(tuple(old[i] for i in ids))
    shortlist = []
    for result in candidates:
        predictions = tuple(CLASSES[i] for i in blend(result['weights'],'challenge').argmax(1))
        if predictions in existing:
            result['status']='duplicate'
            continue
        val, test = result['validation'], result['local_test']
        if (val['accuracy'] < 298/300 or test['accuracy'] < 192/226
                or test['per_class']['start_fire']['recall'] < 61/82):
            result['status']='missed_local_floor'
            continue
        existing.add(predictions)
        target = out/result['name']
        target.mkdir()
        with (target/'submission.csv').open('x',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['id','label'])
            writer.writerows(zip(ids,predictions,strict=True))
        result['status']='ready'
        result['submission_sha256']=sha256(target/'submission.csv')
        shortlist.append(result['name'])
    save_json(out/'comparison.json',dict(baseline=baseline,candidates=candidates,shortlist=shortlist,
              checkpoint_sha256={name:sha256(path) for name,path in snapshots.items()},
              rule='Fixed recipes, ranked by validation macro-F1, then loss. Preserve at least the adjusted model’s validation accuracy, local test accuracy and smoke recall. Reject duplicate labels. No leaderboard scores used.'))
    print(json.dumps(dict(shortlist=shortlist)),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='auto')
    args=parser.parse_args()
    run(args.output,args.device)
