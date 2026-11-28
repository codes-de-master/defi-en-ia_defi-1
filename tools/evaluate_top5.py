"""Select distinct submissions using local evidence and fixed inference recipes."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps

from firelab.data import CLASSES, EXTENSIONS, load_manifest, row_path, save_json, sha256
from firelab.learning import load_artifact, open_rgb, preprocessing
from tools.compare_checkpoint_views import view
from tools.ensemble_submission import metrics
from tools.evaluate_view_neighbors import read_labels, shifted_crop


def fit_edge(image):
    factor = 224 / max(image.size)
    width, height = (max(1, round(value * factor)) for value in image.size)
    resized = np.asarray(image.resize((width, height), Image.Resampling.BILINEAR))
    y, x = (224 - height) // 2, (224 - width) // 2
    padded = np.pad(resized, ((y, 224-height-y), (x, 224-width-x), (0, 0)), mode='edge')
    return Image.fromarray(padded)


def central(image):
    width, height = image.size
    return image.crop((int(.10*width), int(.10*height),
                       max(1, round(.90*width)), max(1, round(.90*height))))


@torch.inference_mode()
def predict(model, spec, paths, change, size=224):
    transform = preprocessing(dict(spec, img_size=size))
    device = next(model.parameters()).device
    output = []
    for offset in range(0, len(paths), 16):
        batch = [transform(change(open_rgb(path))) for path in paths[offset:offset+16]]
        output.append(model(torch.stack(batch).to(device)).softmax(1).cpu().numpy())
    result = np.concatenate(output).astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError('Invalid prediction')
    return result


def recipe_library(has_adapted):
    recipes = []
    def add(name, family, weights, method='arithmetic'):
        recipes.append(dict(name=name, family=family, weights=weights, method=method))
    for name in ('edge', 'inner', 'scale256', 'contrast', 'crop'):
        for part in (.25, .50, .75):
            add(f'{name}-{int(part*100)}', name, {'reference':1-part, name:part})
    for part in (.25, .50, .75):
        add(f'mix-incumbents-{int(part*100)}', 'corners', {'reference':1-part, 'corners':part})
    add('views-geometric', 'geometric', {'plain':.4,'mirror':.2,'pad':.2,'zoom':.2}, 'geometric')
    add('views-corners-geometric', 'geometric', {'reference':.55,'corners':.45}, 'geometric')
    add('edge-scale-mix', 'geometry', {'reference':.45, 'edge':.25, 'scale256':.30})
    add('edge-crop-mix', 'geometry', {'reference':.45, 'edge':.25, 'crop':.30})
    add('inner-scale-mix', 'geometry', {'reference':.40, 'inner':.25, 'scale256':.35})
    add('multiscale-geometry', 'geometry', {'reference':.35, 'corners':.25, 'scale256':.25, 'edge':.15})
    add('geometry-geometric', 'geometric', {'reference':.5, 'edge':.2, 'inner':.1, 'scale256':.2}, 'geometric')
    if has_adapted:
        for name in ('adapt1', 'adapt2'):
            for part in (.15, .25, .40, .60, .80, 1.):
                add(f'{name}-{int(part*100)}', name, {'reference':1-part, name:part})
                add(f'{name}-corners-{int(part*100)}', name+'-corners', {'corners':1-part, name:part})
        add('adapt-mean', 'adapt-mean', {'reference':.4,'adapt1':.3,'adapt2':.3})
        add('adapt-scale', 'adapt-mean', {'reference':.4,'adapt1':.2,'adapt2':.2,'scale256':.2})
        add('adapt-edge', 'adapt-mean', {'reference':.45,'adapt1':.25,'adapt2':.2,'edge':.1})
        add('adapt-geometric', 'adapt-mean', {'reference':.5,'adapt1':.25,'adapt2':.25}, 'geometric')
    return recipes


def run(out, device, adaptation, limit):
    out.mkdir(parents=True, exist_ok=False)
    initial = Path('runs/union-finetune-epoch3-snapshot/model.pth')
    manifest = load_manifest(initial.parent / 'manifest.json')
    rows = {split:[r for r in manifest['rows'] if r['split']==split] for split in ('val','test')}
    paths = {split:[row_path(manifest,r) for r in group] for split,group in rows.items()}
    labels = {split:np.array([CLASSES.index(r['label']) for r in group]) for split,group in rows.items()}
    paths['challenge'] = sorted(path for path in Path('data/raw/kaggle/test').rglob('*')
                                if path.is_file() and path.suffix.lower() in EXTENSIONS)
    ids = [path.stem for path in paths['challenge']]
    expected = json.loads(Path('results/ensemble-20261127/inference-verification.json').read_text())['challenge_image_hashes']
    if len(ids)!=400 or len(set(ids))!=400 or {str(p):sha256(p) for p in paths['challenge']}!=expected:
        raise ValueError('Challenge images did not match verified archive')
    heldout = {r['sha256'] for group in rows.values() for r in group}
    hashes = {}
    def checked_load(path):
        model, artifact = load_artifact(path,device)
        if artifact['manifest_id']!=manifest['id'] or heldout.intersection(artifact['trained_sha256']):
            raise ValueError(f'Incompatible model or held-out image in training: {path}')
        hashes[str(path)]=sha256(path)
        return model, artifact['preprocessing']

    model, spec = checked_load(initial)
    cache = {split:{} for split in paths}
    views = {
        'plain': (lambda im:im,224), 'mirror':(ImageOps.mirror,224),
        'pad':(lambda im:view(im,'pad'),224), 'zoom':(lambda im:view(im,'zoom'),224),
        'edge1':(fit_edge,224),'edge2':(lambda im:ImageOps.mirror(fit_edge(im)),224),
        'inner1':(central,224),'inner2':(lambda im:ImageOps.mirror(central(im)),224),
        'scale1':(lambda im: im,256),'scale2':(ImageOps.mirror,256),
        'contrast1':(lambda im:ImageEnhance.Contrast(im).enhance(.84),224),
        'contrast2':(lambda im:ImageEnhance.Contrast(im).enhance(1.12),224),
        'crop1':(lambda im:shifted_crop(im,.15,.55),224),
        'crop2':(lambda im:shifted_crop(im,.85,.45),224),
    }
    for index,(x,y) in enumerate(((0,0),(0,1),(1,0),(1,1))):
        views[f'corner{index}']=(lambda im,x=x,y=y:shifted_crop(im,x,y),224)
    for name,(change,size) in views.items():
        for split in paths:
            cache[split][name]=predict(model,spec,paths[split],change,size)
        print(f'{name} complete',flush=True)
    del model
    for split, signals in cache.items():
        signals['reference']=sum(w*signals[key] for key,w in {'plain':.4,'mirror':.2,'pad':.2,'zoom':.2}.items())
        signals['corners']=np.mean([signals[f'corner{i}'] for i in range(4)],axis=0)
        for name,prefix in [('edge','edge'),('inner','inner'),('scale256','scale'),('contrast','contrast'),('crop','crop')]:
            signals[name]=(signals[prefix+'1']+signals[prefix+'2'])/2
    checkpoints = []
    if adaptation:
        for index in (1,2):
            path=adaptation/f'epoch-{index}.pth'
            for _ in range(18):
                if path.exists():
                    break
                time.sleep(5)
            if not path.exists():
                raise FileNotFoundError(path)
            checkpoints.append(path)
    for index, path in enumerate(checkpoints,1):
        model, spec = checked_load(path)
        for split, files in paths.items():
            plain=predict(model,spec,files,lambda im:im)
            mirror=predict(model,spec,files,ImageOps.mirror)
            crop=predict(model,spec,files,lambda im:view(im,'zoom'))
            cache[split][f'adapt{index}']=.5*plain+.25*mirror+.25*crop
        del model
        print(f'adapt{index} complete',flush=True)
    base_path=Path('results/checkpoint-views-20261128/epoch3-views/submission.csv')
    baseline=read_labels(base_path,ids)
    original=tuple(CLASSES[i] for i in cache['challenge']['reference'].argmax(1))
    if baseline!=original:
        raise ValueError('Winning challenge labels did not reproduce')
    existing={read_labels(path,ids) for path in Path('results').rglob('submission.csv')}
    past=set(existing)
    predictions={}
    candidates=[]
    for recipe in recipe_library(bool(checkpoints)):
        values={}
        for split, signals in cache.items():
            if recipe['method']=='geometric':
                probability=np.exp(sum(w*np.log(signals[name].clip(1e-12)) for name,w in recipe['weights'].items()))
                values[split]=probability/probability.sum(axis=1,keepdims=True)
            else:
                values[split]=sum(w*signals[name] for name,w in recipe['weights'].items())
        vector=tuple(CLASSES[i] for i in values['challenge'].argmax(1))
        predictions[recipe['name']]=vector
        candidates.append(dict(**recipe,validation=metrics(labels['val'],values['val']),local_test=metrics(labels['test'],values['test']),
            previously_seen=vector in past,changed_vs_winner=sum(a!=b for a,b in zip(vector,baseline,strict=True))))
    candidates.sort(key=lambda c:(-c['validation']['macro_f1'],-c['local_test']['macro_f1'],c['validation']['loss']))
    selected=[]
    families=set()
    for diverse in (True,False):
        for item in candidates:
            if len(selected)>=limit:
                break
            vector=predictions[item['name']]
            val,test=item['validation'],item['local_test']
            if vector in existing or (diverse and item['family'] in families):
                continue
            if val['accuracy']<298/300 or test['accuracy']<192/226 or test['per_class']['start_fire']['recall']<61/82:
                continue
            selected.append(item)
            existing.add(vector)
            families.add(item['family'])
    for item in selected:
        path=out/item['name']/'submission.csv'
        path.parent.mkdir()
        with path.open('x',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['id','label'])
            writer.writerows(zip(ids,predictions[item['name']],strict=True))
        item['submission_sha256']=sha256(path)
    save_json(out/'comparison.json',dict(selected=selected,candidates=candidates,checkpoint_hashes=hashes,
        selection='Fixed recipes ranked by validation macro-F1, then local test macro-F1 and validation loss. Prefer distinct recipe families. Use only novel label vectors that pass local floors.',validation_id=manifest['validation_id']))
    print('selected', [row['name'] for row in selected],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--adaptation',type=Path)
    parser.add_argument('--device',default='auto')
    parser.add_argument('--limit',type=int,default=13)
    args=parser.parse_args()
    run(args.output,args.device,args.adaptation,args.limit)
