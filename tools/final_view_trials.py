"""Prepare two distinct, locally selected candidates for the fire challenge."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from firelab.data import CLASSES, EXTENSIONS, load_manifest, row_path, save_json, sha256
from firelab.learning import load_artifact
from tools.compare_checkpoint_views import probabilities
from tools.ensemble_submission import metrics


def run(out, device):
    out.mkdir(parents=True, exist_ok=False)
    e3 = Path('runs/union-finetune-epoch3-snapshot/model.pth')
    e5 = Path('runs/union-finetune-20261127/model.pth')
    manifest = load_manifest(e3.parent/'manifest.json')
    images = {}
    labels = {}
    for split in ('val','test'):
        rows = [row for row in manifest['rows'] if row['split'] == split]
        images[split] = [row_path(manifest,row) for row in rows]
        labels[split] = np.array([CLASSES.index(row['label']) for row in rows])
    images['challenge'] = sorted(path for path in Path('data/raw/kaggle/test').rglob('*')
                                 if path.is_file() and path.suffix.lower() in EXTENSIONS)
    expected = json.loads(Path('results/ensemble-20261127/inference-verification.json').read_text())['challenge_image_hashes']
    ids = [path.stem for path in images['challenge']]
    if len(ids) != 400 or len(set(ids)) != 400 or {str(p):sha256(p) for p in images['challenge']} != expected:
        raise ValueError('Challenge inputs changed')
    cache = {}
    for checkpoint, prefix, recipe_views in [(e3, 'e3', ('plain','mirror','pad','zoom')),
                                             (e5, 'e5', ('plain','mirror','zoom'))]:
        model, artifact = load_artifact(checkpoint, device)
        if artifact['manifest_id'] != manifest['id']:
            raise ValueError('Checkpoint manifest mismatch')
        for name in recipe_views:
            cache[prefix+'_'+name] = {split:probabilities(model,artifact['preprocessing'],paths,name)
                                     for split,paths in images.items()}
            print(prefix+'_'+name+' ready',flush=True)
        del model, artifact
    with Path('results/checkpoint-views-20261128/epoch3-views/submission.csv').open() as stream:
        prior = {row['id']:row['label'] for row in csv.DictReader(stream)}
    for split in images:
        original = .4*cache['e3_plain'][split]+.2*cache['e3_mirror'][split]+.2*cache['e3_pad'][split]+.2*cache['e3_zoom'][split]
        later = .5*cache['e5_plain'][split]+.25*cache['e5_mirror'][split]+.25*cache['e5_zoom'][split]
        cache.setdefault('reference',{})[split]=original
        cache.setdefault('later_views',{})[split]=later
    if tuple(prior[i] for i in ids) != tuple(CLASSES[i] for i in cache['reference']['challenge'].argmax(1)):
        raise ValueError('Original winning predictions were not reproduced')
    recipes = {
        'e3-e5-small': {'reference':.85,'later_views':.15},
        'e3-e5-quarter': {'reference':.75,'later_views':.25},
        'e3-e5-third': {'reference':2/3,'later_views':1/3},
        'e3-e5-half': {'reference':.5,'later_views':.5},
        'e3-extra-context': {'e3_plain':.55,'e3_mirror':.20,'e3_pad':.10,'e3_zoom':.15},
        'e3-extra-mirror': {'e3_plain':.35,'e3_mirror':.35,'e3_pad':.15,'e3_zoom':.15},
        'e3-extra-zoom': {'e3_plain':.35,'e3_mirror':.15,'e3_pad':.15,'e3_zoom':.35},
    }
    existing = set()
    for path in Path('results').rglob('submission.csv'):
        with path.open() as stream:
            rows={row['id']:row['label'] for row in csv.DictReader(stream)}
        if rows.keys() == set(ids):
            existing.add(tuple(rows[i] for i in ids))
    review=[]
    predictions={}
    for name,weights in recipes.items():
        p={split:sum(weight*cache[key][split] for key,weight in weights.items()) for split in images}
        predicted=tuple(CLASSES[i] for i in p['challenge'].argmax(1))
        predictions[name]=predicted
        review.append(dict(name=name, weights=weights, validation=metrics(labels['val'],p['val']),
                           local_test=metrics(labels['test'],p['test']), duplicate=predicted in existing))
    review.sort(key=lambda row:(-row['validation']['macro_f1'],-row['local_test']['accuracy'],row['validation']['loss']))
    chosen=[]
    for family in ('e3-e5','e3-extra'):
        entry=next((row for row in review if row['name'].startswith(family) and not row['duplicate']
                    and row['validation']['accuracy']>=298/300 and row['local_test']['accuracy']>=192/226
                    and predictions[row['name']] not in existing),None)
        if entry:
            chosen.append(entry)
            existing.add(predictions[entry['name']])
    for entry in review:
        if len(chosen)==2:
            break
        if (not entry['duplicate'] and entry['validation']['accuracy']>=298/300
                and entry['local_test']['accuracy']>=192/226 and predictions[entry['name']] not in existing):
            chosen.append(entry)
            existing.add(predictions[entry['name']])
    for item in chosen:
        name=item['name']
        directory=out/name
        directory.mkdir()
        with (directory/'submission.csv').open('x',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['id','label'])
            writer.writerows(zip(ids,predictions[name],strict=True))
        item['submission_sha256']=sha256(directory/'submission.csv')
        item['changed_vs_winner']=sum(a!=prior[i] for i,a in zip(ids,predictions[name],strict=True))
    save_json(out/'comparison.json',dict(selected=chosen,candidates=review,checkpoint_hashes={str(e3):sha256(e3),str(e5):sha256(e5)},
              selection='One candidate per family when available. Rank by validation macro-F1, local test accuracy and validation loss. Drop previously submitted label vectors.'))
    print([r['name'] for r in chosen],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='auto')
    args=parser.parse_args()
    run(args.output,args.device)
