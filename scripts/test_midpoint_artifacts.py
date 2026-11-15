"""Mutation checks for the committed experiment summaries; no private evidence."""
import csv
import hashlib
import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location('midpoint_verifier', Path(__file__).with_name('verify_midpoint_artifacts.py'))
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


class ArtifactChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.bundle = Path(self.temp.name) / 'bundle'
        self.gpu = Path(self.temp.name) / 'qwen/results'
        shutil.copytree(verifier.BUNDLE, self.bundle)
        shutil.copytree(verifier.GPU, self.gpu)
        shutil.copy2(verifier.GPU.parent / 'HPML_Qwen_GPU_Profiling.ipynb', self.gpu.parent)
        self.enterContext(patch.object(verifier, 'BUNDLE', self.bundle))
        self.enterContext(patch.object(verifier, 'GPU', self.gpu))

    def replace_csv_and_hash(self, folder, relative, change):
        path = folder / relative
        with path.open(newline='') as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        change(rows)
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        index = folder / 'SHA256SUMS'
        entries = []
        for line in index.read_text().splitlines():
            digest, name = line.split('  ', 1)
            if name == relative:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            entries.append(f'{digest}  {name}\n')
        index.write_text(''.join(entries))

    def test_inflated_score_rejected_even_with_updated_checksum(self):
        def inflate(rows):
            next(r for r in rows if r['evaluator_passed'] == 'False')['evaluator_passed'] = 'True'
        self.replace_csv_and_hash(self.bundle, 'completion-recovery/scenario-metrics.csv', inflate)
        with self.assertRaisesRegex(ValueError, 'Combined upstream score mismatch'):
            verifier.verify()

    def test_duplicate_gpu_repeat_rejected_even_with_updated_checksum(self):
        def duplicate(rows):
            rows[1]['repeat'] = rows[0]['repeat']
        self.replace_csv_and_hash(self.gpu, 'inference_raw.csv', duplicate)
        with self.assertRaisesRegex(ValueError, 'Repeat mismatch'):
            verifier.verify()


if __name__ == '__main__':
    unittest.main()
