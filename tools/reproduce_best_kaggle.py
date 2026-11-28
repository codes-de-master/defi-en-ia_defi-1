"""Reproduce the 98.5% public Kaggle submission from the epoch 3 checkpoint."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from firelab.data import CLASSES, EXTENSIONS, sha256
from firelab.learning import load_artifact
from tools.compare_checkpoint_views import probabilities
from tools.evaluate_top5 import predict
from tools.evaluate_view_neighbors import shifted_crop


CHECKPOINT_SHA256 = '9d9c6dcdc00f0a227e11b04767b3dbc8046193d0cb7a9e68812aa7b0def89dfd'
SUBMISSION_SHA256 = 'cb3078404f5e83e2d3dca89ab020a7ac119a506e85a3f54e9645812174134994'


def reproduce(checkpoint, folder, output, device):
    if output.exists():
        raise FileExistsError(output)
    if sha256(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError('Les poids ne correspondent pas au checkpoint publié.')
    images = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    ids = [image.stem for image in images]
    metadata_path = Path(__file__).resolve().parents[1] / 'results/ensemble-20261127/inference-verification.json'
    expected = json.loads(metadata_path.read_text())['challenge_image_hashes']
    by_id = {Path(path).stem: image_hash for path, image_hash in expected.items()}
    if len(images) != 400 or len(set(ids)) != 400 or {image.stem: sha256(image) for image in images} != by_id:
        raise ValueError('Les 400 images ne correspondent pas à l’archive du challenge.')

    model, artifact = load_artifact(checkpoint, device)
    spec = artifact['preprocessing']
    original = sum(weight * probabilities(model, spec, images, kind)
                   for kind, weight in [('plain', .4), ('mirror', .2), ('pad', .2), ('zoom', .2)])
    corners = [predict(model, spec, images, lambda image: shifted_crop(image, x, y))
               for x, y in ((0, 0), (0, 1), (1, 0), (1, 1))]
    final = .25 * original + .75 * np.mean(corners, axis=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'label'])
        writer.writerows((i, CLASSES[p.argmax()]) for i, p in zip(ids, final, strict=True))
    digest = sha256(output)
    print(json.dumps(dict(rows=len(ids), sha256=digest, reference_identical=digest == SUBMISSION_SHA256)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('runs/union-finetune-epoch3-snapshot/model.pth'))
    parser.add_argument('--folder', type=Path, default=Path('data/raw/kaggle/test'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    reproduce(args.model, args.folder, args.output, args.device)
