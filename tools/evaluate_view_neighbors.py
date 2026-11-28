"""Evaluate off-centre crops and training-only nearest-neighbor votes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from firelab.data import CLASSES, EXTENSIONS, load_manifest, row_path, save_json, sha256
from firelab.learning import load_artifact, open_rgb, preprocessing
from tools.compare_checkpoint_views import view
from tools.ensemble_submission import metrics


def shifted_crop(image, horizontal, vertical):
    width, height = image.size
    crop_w, crop_h = max(1, round(.88*width)), max(1, round(.88*height))
    left = round((width-crop_w)*horizontal)
    top = round((height-crop_h)*vertical)
    return image.crop((left, top, left+crop_w, top+crop_h))


@torch.inference_mode()
def forward(model, transform, paths, change, embeddings=False):
    device = next(model.parameters()).device
    output = []
    for offset in range(0,len(paths),16):
        batch = torch.stack([transform(change(open_rgb(p))) for p in paths[offset:offset+16]]).to(device)
        if embeddings:
            result = model.forward_head(model.forward_features(batch),pre_logits=True)
        else:
            result = model(batch).softmax(1)
        output.append(result.cpu())
    return torch.cat(output)


def neighbors(train, labels, groups, queries, limits=(7,19)):
    scores = normalize(queries) @ normalize(train).T
    closest = scores.topk(min(192,len(train)),dim=1)
    results = {limit:[] for limit in limits}
    for distances, indices in zip(closest.values.tolist(),closest.indices.tolist(),strict=True):
        used = set()
        hits = []
        for similarity, index in zip(distances,indices,strict=True):
            if groups[index] in used:
                continue
            used.add(groups[index])
            hits.append((similarity,labels[index]))
            if len(hits)==max(limits):
                break
        if len(hits)<max(limits):
            raise ValueError('Too few distinct training groups for the neighbor vote')
        for limit in limits:
            sample=hits[:limit]
            weight=np.exp((np.array([s for s,_ in sample])-sample[0][0])/.10)
            tally=np.bincount([label for _,label in sample],weights=weight,minlength=len(CLASSES))
            results[limit].append(tally/tally.sum())
    return {k:np.stack(v) for k,v in results.items()}


def read_labels(path, ids):
    with path.open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    mapping={row['id']:row['label'] for row in rows}
    return tuple(mapping[i] for i in ids) if mapping.keys()==set(ids) and len(mapping)==len(rows) else None


def run(output, device):
    output.mkdir(parents=True,exist_ok=False)
    weights=Path('runs/union-finetune-epoch3-snapshot/model.pth')
    model,artifact=load_artifact(weights,device)
    manifest=load_manifest(weights.parent/'manifest.json')
    if artifact['manifest_id']!=manifest['id']:
        raise ValueError('Checkpoint manifest mismatch')
    parts={split:[r for r in manifest['rows'] if r['split']==split] for split in ('train','val','test')}
    heldout={r['sha256'] for split in ('val','test') for r in parts[split]}
    if heldout.intersection(artifact['trained_sha256']):
        raise ValueError('Held-out image seen during model training')
    paths={split:[row_path(manifest,r) for r in rows] for split,rows in parts.items()}
    labels={split:np.array([CLASSES.index(r['label']) for r in rows]) for split,rows in parts.items()}
    paths['challenge']=sorted(p for p in Path('data/raw/kaggle/test').rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    ids=[p.stem for p in paths['challenge']]
    expected=json.loads(Path('results/ensemble-20261127/inference-verification.json').read_text())['challenge_image_hashes']
    if len(ids)!=400 or len(set(ids))!=400 or {str(p):sha256(p) for p in paths['challenge']}!=expected:
        raise ValueError('Challenge inputs changed')
    transform=preprocessing(artifact['preprocessing'])
    partitions=('val','test','challenge')
    train=forward(model,transform,paths['train'],lambda image:image,embeddings=True)
    groups=[r['group'] for r in parts['train']]
    print(f'Extracted {len(train)} training embeddings',flush=True)
    probs={split:{} for split in partitions}
    for split in partitions:
        common=probs[split]
        features=forward(model,transform,paths[split],lambda image:image,embeddings=True)
        with torch.inference_mode():
            common['plain']=model.head.fc(features.to(next(model.parameters()).device)).softmax(1).cpu().numpy().astype('float64')
        for name in ('mirror','pad','zoom'):
            common[name]=forward(model,transform,paths[split],lambda image:view(image,name)).numpy().astype('float64')
        common['reference']=.4*common['plain']+.2*common['mirror']+.2*common['pad']+.2*common['zoom']
        crops=[forward(model,transform,paths[split],lambda image:shifted_crop(image,x,y)).numpy()
               for x,y in ((0.,0.),(1.,0.),(0.,1.),(1.,1.))]
        common['offset']=np.mean(crops,axis=0).astype('float64')
        for k,v in neighbors(train,labels['train'],groups,features).items():
            common[f'knn{k}']=v
        print(f'{split}: original, crops and neighbor votes ready',flush=True)
    previous=read_labels(Path('results/checkpoint-views-20261128/epoch3-views/submission.csv'),ids)
    reproduced=tuple(CLASSES[i] for i in probs['challenge']['reference'].argmax(1))
    if previous!=reproduced:
        raise ValueError('The original winning predictions were not reproduced')
    existing={read_labels(p,ids) for p in Path('results').rglob('submission.csv')}
    recipes={'offset':[], 'neighbor':[], 'combined':[]}
    for amount in (.15,.25,.40,.55,.70,1.):
        recipes['offset'].append({'reference':1.-amount,'offset':amount})
    for k in ('knn7','knn19'):
        for amount in (.15,.25,.35,.50,.65,1.):
            recipes['neighbor'].append({'reference':1.-amount,k:amount})
    for amount in (.15,.25,.35):
        recipes['combined'].append({'reference':.65-amount,'knn19':amount,'offset':.35})
    candidates=[]
    predictions={}
    for family, options in recipes.items():
        for index, weights_by_view in enumerate(options,1):
            name=f'{family}-{index:02}'
            mixed={split:sum(w*probs[split][v] for v,w in weights_by_view.items()) for split in partitions}
            vector=tuple(CLASSES[i] for i in mixed['challenge'].argmax(1))
            predictions[name]=vector
            candidates.append(dict(name=name,family=family,weights=weights_by_view,
                validation=metrics(labels['val'],mixed['val']),local_test=metrics(labels['test'],mixed['test']),
                duplicate=vector in existing,changed_vs_winner=sum(a!=b for a,b in zip(vector,previous,strict=True))))
    candidates.sort(key=lambda c:(-c['validation']['macro_f1'],-c['local_test']['macro_f1'],c['validation']['loss']))
    selected=[]
    for item in candidates:
        vector=predictions[item['name']]
        if vector in existing or any(s['family']==item['family'] for s in selected):
            continue
        if item['validation']['accuracy']<298/300 or item['local_test']['accuracy']<192/226:
            continue
        selected.append(item)
        existing.add(vector)
        if len(selected)==2:
            break
    for item in candidates:
        if len(selected)==2:
            break
        vector=predictions[item['name']]
        if vector in existing or item['validation']['accuracy']<298/300 or item['local_test']['accuracy']<192/226:
            continue
        selected.append(item)
        existing.add(vector)
    for item in selected:
        destination=output/item['name']/'submission.csv'
        destination.parent.mkdir()
        with destination.open('x',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['id','label'])
            writer.writerows(zip(ids,predictions[item['name']],strict=True))
        item['submission_sha256']=sha256(destination)
    save_json(output/'comparison.json',dict(selected=selected,candidates=candidates,checkpoint_sha256=sha256(weights),
        train_rows=len(train),validation_id=manifest['validation_id'],
        rule='Select distinct, locally competitive vectors from different recipe families, ranked by validation macro-F1 and local macro-F1. Neighbor labels come only from training.'))
    print([item['name'] for item in selected],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='auto')
    args=parser.parse_args()
    run(args.output,args.device)
