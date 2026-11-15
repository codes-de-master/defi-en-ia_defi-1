"""Vérifie l'isolation globale, y compris les doublons entre bases."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from firelab.data import inventory, load_manifest
from firelab.experiments import common_manifests
from test_pipeline import synthetic


class CommonValidationTests(unittest.TestCase):
    def test_shared_holdout_has_no_cross_base_or_test_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            roots = {name: root / name for name in ['A', 'B', 'C', 'D', 'test']}
            for i, (name, path) in enumerate(roots.items()):
                synthetic(path, per_class=9 if name != 'test' else 2, seed=100 + i)
            shutil.copyfile(roots['A'] / 'fire/00.png', roots['B'] / 'fire/shared.png')
            shutil.copyfile(roots['test'] / 'fire/00.png', roots['D'] / 'fire/leak.png')
            rows = [dict(r, root=name) for name, path in roots.items() for r in inventory(path)[0]]
            a = common_manifests(rows, roots, root / 'one', target=3)
            b = common_manifests(rows, roots, root / 'two', target=3)
            self.assertEqual(a, b)
            validations = []
            for name in 'ABCD':
                m = load_manifest(root / 'one' / f'manifest-{name}.json')
                groups = {split: {r['group'] for r in m['rows'] if r['split'] == split}
                          for split in ['train', 'val', 'test']}
                self.assertFalse(groups['train'] & groups['val'])
                self.assertFalse(groups['train'] & groups['test'])
                self.assertFalse(groups['val'] & groups['test'])
                validations.append([r for r in m['rows'] if r['split'] == 'val'])
            self.assertTrue(all(v == validations[0] for v in validations))
            self.assertEqual(len({r['sha256'] for r in validations[0]}), len(validations[0]))
