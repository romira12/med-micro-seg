import csv
import tempfile
import unittest
from pathlib import Path

from smallmedseg.data import read_manifest, split_pairs


class SplitIntegrityTests(unittest.TestCase):
    def test_tcga_slides_from_one_participant_stay_together(self):
        names = ['TCGA-AA-0001-01Z-00-DX1', 'TCGA-AA-0001-02Z-00-DX2',
                 'TCGA-AA-0002-01Z-00-DX1', 'TCGA-AA-0003-01Z-00-DX1',
                 'TCGA-AA-0004-01Z-00-DX1']
        rows = split_pairs([(Path(n + '.png'), Path(n + '_mask.png')) for n in names])
        patient = [r for r in rows if r['case_id'] == 'tcga-aa-0001']
        self.assertEqual(len(patient), 2)
        self.assertEqual(len({r['split'] for r in patient}), 1)

    def test_leakage_is_rejected_before_filtering_test_split(self):
        with tempfile.TemporaryDirectory() as temp:
            manifest = Path(temp) / 'manifest.csv'
            with manifest.open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['image', 'mask', 'case_id', 'split'])
                writer.writerow(['a.png', 'a_mask.png', 'patient1', 'train'])
                writer.writerow(['b.png', 'b_mask.png', 'patient1', 'test'])
            with self.assertRaisesRegex(ValueError, 'Data leakage'):
                read_manifest(manifest, 'test')


if __name__ == '__main__':
    unittest.main()
