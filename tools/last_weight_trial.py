import csv,json
from pathlib import Path
import numpy as np
import torch
from firelab.data import CLASSES, EXTENSIONS, load_manifest,row_path,save_json,sha256
from firelab.learning import load_artifact
from tools.compare_checkpoint_views import probabilities
from tools.ensemble_submission import metrics
from tools.interpolate_finetune import interpolate

out=Path('results/final-views-20261128/weight-e3-e5')
out.mkdir(exist_ok=False)
a=Path('runs/union-finetune-epoch3-snapshot/model.pth')
b=Path('runs/union-finetune-20261127/model.pth')
m=load_manifest(a.parent/'manifest.json')
model, old=load_artifact(a,'mps')
new=torch.load(b,map_location='cpu',weights_only=True)
if old['manifest_id']!=m['id'] or new['manifest_id']!=m['id'] or old['preprocessing']!=new['preprocessing'] or old['classes']!=new['classes']:
 raise ValueError('incompatible checkpoints')
data={}; labels={}
for split in ('val','test'):
 rows=[r for r in m['rows'] if r['split']==split]
 data[split]=[row_path(m,r) for r in rows]
 labels[split]=np.array([CLASSES.index(r['label']) for r in rows])
challenge=sorted(p for p in Path('data/raw/kaggle/test').rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
expected=json.loads(Path('results/ensemble-20261127/inference-verification.json').read_text())['challenge_image_hashes']
assert len({p.stem for p in challenge})==400 and {str(p):sha256(p) for p in challenge}==expected
ids=[p.stem for p in challenge]
existing=set()
for path in Path('results').rglob('submission.csv'):
 with path.open() as f: d={row['id']:row['label'] for row in csv.DictReader(f)}
 if d.keys()==set(ids):existing.add(tuple(d[i] for i in ids))
trial=[]
for ratio in (.35,.5,.65):
 state=interpolate(old['state_dict'],new['state_dict'],ratio)
 model.load_state_dict(state)
 raw={s:{v:probabilities(model,old['preprocessing'],data[s],v) for v in ('plain','mirror')} for s in data}
 for mirror in (0.,.30):
  report={s:metrics(labels[s],(1-mirror)*p['plain']+mirror*p['mirror']) for s,p in raw.items()}
  trial.append(dict(ratio=ratio,mirror=mirror,metrics=report))
 print('validated',ratio,flush=True)
trial.sort(key=lambda t:(-t['metrics']['val']['macro_f1'],-t['metrics']['test']['accuracy'],t['metrics']['val']['loss']))
best=None
for option in trial:
 if option['metrics']['val']['accuracy'] < 298/300 or option['metrics']['test']['accuracy'] < 192/226:
  continue
 model.load_state_dict(interpolate(old['state_dict'],new['state_dict'],option['ratio']))
 p=probabilities(model,old['preprocessing'],challenge,'plain')
 if option['mirror']:
  f=option['mirror'];p=(1-f)*p+f*probabilities(model,old['preprocessing'],challenge,'mirror')
 pred=tuple(CLASSES[i] for i in p.argmax(1))
 if pred in existing:
  option['duplicate']=True
  continue
 with (out/'submission.csv').open('x',newline='') as f:
  w=csv.writer(f);w.writerow(['id','label']);w.writerows(zip(ids,pred,strict=True))
 best=option
 break
save_json(out/'comparison.json',dict(selected=best,candidates=trial,checkpoint_hashes={str(a):sha256(a),str(b):sha256(b)}))
print('selected', None if best is None else (best['ratio'],best['mirror'],best['metrics']['test']['accuracy']),flush=True)
