"""Ensure models cannot vote on mismatched images or labels."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from tools.ensemble_submission import aligned_predictions, metrics


class EnsembleTests(unittest.TestCase):
    def test_align_by_image_path_and_reject_changed_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = [Path(tmp) / n for n in ['a.csv', 'b.csv']]
            rows = [['a.jpg', 'fire', .8, .1, .1], ['b.jpg', 'no_fire', .2, .7, .1]]
            def write(path, data):
                with path.open('w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['path', 'true', 'p_fire', 'p_no_fire', 'p_start_fire'])
                    w.writerows(data)
            write(a, rows)
            write(b, rows[::-1])
            keys, y, arrays = aligned_predictions([a, b])
            self.assertEqual(keys, ['a.jpg', 'b.jpg'])
            np.testing.assert_array_equal(arrays[0], arrays[1])
            rows[0][1] = 'start_fire'
            write(b, rows)
            with self.assertRaises(ValueError):
                aligned_predictions([a, b])
            rows[0][1] = 'fire'
            rows[0][0] = 'other.jpg'
            write(b, rows)
            with self.assertRaises(ValueError):
                aligned_predictions([a, b])

    def test_macro_f1_counts_missed_classes(self):
        result = metrics(np.array([0, 1, 2]), np.array([[.8,.1,.1], [.2,.7,.1], [.5,.3,.2]]))
        self.assertAlmostEqual(result['accuracy'], 2/3)
        self.assertAlmostEqual(result['macro_f1'], (2/3+1)/3)
        self.assertEqual(result['confusion'], [[1,0,0],[0,1,0],[1,0,0]])


if __name__ == '__main__':
    unittest.main()
