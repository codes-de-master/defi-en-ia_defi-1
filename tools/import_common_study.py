"""Importe l'archive légère Colab en contrôlant identité et absence de fuite.

Usage : python tools/import_common_study.py runs/defi1-experiences-20261115.zip
Les originaux de provenance restent dans runs/, ignoré par Git.
"""
import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from firelab.data import digest, save_json, sha256

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_ID = '8a134ac47d4840acde355331355f1fd42a71f9c76eb536f754d92eabd1484727'


def main(archive):
    archive = Path(archive)
    destination = ROOT / 'runs/experiments-20261115-imported'
    curated = ROOT / 'results/experiments-20261115'
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory() as tmp:
        unpacked = Path(tmp)
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError('Archive corrompue')
            for item in z.infolist():
                if not (unpacked / item.filename).resolve().is_relative_to(unpacked.resolve()):
                    raise ValueError('Chemin ZIP externe')
            z.extractall(unpacked)
        manifests = []
        for base in 'ABCD':
            path = unpacked / 'manifests' / f'manifest-{base}.json'
            m = json.loads(path.read_text())
            expected = digest({k: v for k, v in m.items() if k not in {'roots', 'groups_csv', 'id'}})
            assert m['id'] == expected
            assert m['validation_id'] == VALIDATION_ID
            assert digest([r for r in m['rows'] if r['split'] == 'val']) == VALIDATION_ID
            groups = {s: {r['group'] for r in m['rows'] if r['split'] == s}
                      for s in ['train', 'val', 'test']}
            assert not groups['train'] & groups['val']
            assert not groups['train'] & groups['test']
            assert not groups['val'] & groups['test']
            manifests.append(m)
        selection = json.loads((unpacked / 'final-selection.json').read_text())
        assert selection['validation_id'] == VALIDATION_ID
        assert (unpacked / 'final/test/metrics.json').is_file()
        shutil.copytree(unpacked, destination)
        for path in destination.rglob('*'):
            if not path.is_file() or path.suffix not in {'.json', '.csv', '.png', '.txt', '.py'}:
                continue
            if path.name == 'inventory.json':
                continue
            relative = path.relative_to(destination)
            target = curated / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == '.json':
                data = json.loads(path.read_text())
                if isinstance(data, dict) and 'roots' in data and 'rows' in data:
                    data['roots'] = {b: f'data/raw/{b}/DB_{b}' for b in 'ABCD'} | {'test': 'data/raw/test/test'}
                save_json(target, data)
            else:
                shutil.copyfile(path, target)
        save_json(curated / 'import-provenance.json', {
            'archive': archive.name, 'sha256': sha256(archive),
            'validation_id': VALIDATION_ID, 'manifests_verified': 4,
            'raw_archive_and_logs': 'Conservés localement sous runs/ ; non versionnés.'})
    print(curated)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    main(parser.parse_args().archive)
