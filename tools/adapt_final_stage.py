"""Adapt the last ConvNeXt stage with mild appearance and scale augmentation."""

import argparse
import copy
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torchvision import transforms

from firelab.data import CLASSES, load_manifest, row_path, save_json, sha256
from firelab.learning import load_artifact, open_rgb


def run(output, device):
    parent = Path('runs/union-finetune-epoch3-snapshot/model.pth')
    model, artifact = load_artifact(parent, device)
    manifest = load_manifest(parent.parent / 'manifest.json')
    if artifact['manifest_id'] != manifest['id']:
        raise ValueError('Checkpoint provenance does not match manifest')
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(2811)
    randomizer = random.Random(2811)
    by_label = defaultdict(list)
    heldout = {r['sha256'] for r in manifest['rows'] if r['split'] != 'train'}
    if heldout.intersection(artifact['trained_sha256']):
        raise ValueError('Parent trained on a held-out image')
    for row in manifest['rows']:
        if row['split'] == 'train':
            by_label[row['label']].append(row)
    sample = []
    for label in CLASSES:
        rows = by_label[label]
        randomizer.shuffle(rows)
        by_group = {}
        for row in rows:
            by_group.setdefault(row['group'], row)
        sample.extend(list(by_group.values())[:384])
    randomizer.shuffle(sample)
    spec = artifact['preprocessing']
    transform = transforms.Compose([
        transforms.RandomResizedCrop(spec['img_size'], scale=(.75, 1.), ratio=(.85, 1.18), antialias=True),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=.12, contrast=.18, saturation=.12, hue=.015),
        transforms.ToTensor(), transforms.Normalize(spec['mean'], spec['std']),
    ])
    model.requires_grad_(False)
    model.stages[-1].requires_grad_(True)
    model.head.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {'params': model.stages[-1].parameters(), 'lr': 5e-6},
        {'params': model.head.parameters(), 'lr': 1.5e-5},
    ], weight_decay=1e-3)
    loss = nn.CrossEntropyLoss(label_smoothing=.025)
    actual_device = next(model.parameters()).device
    records = []
    for epoch in range(2):
        randomizer.shuffle(sample)
        losses = []
        for start in range(0, len(sample), 12):
            rows = sample[start:start+12]
            batch = torch.stack([transform(open_rgb(row_path(manifest, r))) for r in rows]).to(actual_device)
            y = torch.tensor([CLASSES.index(r['label']) for r in rows],device=actual_device)
            optimizer.zero_grad(set_to_none=True)
            objective = loss(model(batch), y)
            objective.backward()
            optimizer.step()
            losses.append(objective.item())
            if (start//12+1)%24==0:
                print(f'epoch {epoch+1}, batch {start//12+1}, loss {sum(losses)/len(losses):.4f}',flush=True)
        path = output / f'epoch-{epoch+1}.pth'
        derivative = copy.copy(artifact)
        derivative['state_dict'] = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
        derivative['adaptation'] = dict(epoch=epoch+1,seed=2811,sample_rows=len(sample),
            parent_sha256=sha256(parent),last_stage_lr=5e-6,head_lr=1.5e-5,
            augmentation='RandomResizedCrop, horizontal flip, mild colour jitter')
        torch.save(derivative,path.with_suffix('.partial'))
        path.with_suffix('.partial').rename(path)
        records.append(dict(epoch=epoch+1,training_loss=sum(losses)/len(losses),checkpoint=str(path),sha256=sha256(path)))
        print(records[-1],flush=True)
    save_json(output/'training.json',dict(epochs=records,
        sampled_hashes=sorted(row['sha256'] for row in sample),manifest_id=manifest['id']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='auto')
    args=parser.parse_args()
    run(args.output,args.device)
