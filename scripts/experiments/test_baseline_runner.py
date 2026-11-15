import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('baseline', Path(__file__).with_name('run_api_baseline.py'))
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


class RunnerTests(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(len(baseline.IDS), 64)
        self.assertNotIn(62, baseline.IDS)
        self.assertEqual(set(baseline.IDS[::2]) | set(baseline.IDS[1::2]), set(baseline.IDS))

    def test_atomic_save(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'result.json'
            baseline.save(p, {'status': 'completed'})
            self.assertEqual(json.loads(p.read_text())['status'], 'completed')
            self.assertFalse(p.with_suffix('.json.tmp').exists())

    def test_process_timeout(self):
        with tempfile.TemporaryDirectory() as d:
            rc = baseline.call([sys.executable, '-c', 'import time; time.sleep(10)'],
                               env=dict(os.environ), cwd=Path(d), log=Path(d) / 'log', timeout=0.1)
            self.assertEqual(rc, 124)

    def test_operation_measurements_do_not_claim_additive_phases(self):
        doc = {'trajectory': {'turns': [{'input_tokens': 100, 'output_tokens': 20,
               'duration_ms': 1000, 'tool_calls': [
                   {'name': 'code_exec', 'duration_ms': 300},
                   {'name': 'wo__list_workorders', 'duration_ms': 100}]}]}}
        m = baseline.operations(doc)
        self.assertEqual(m['tokens_in'], 100)
        self.assertEqual(m['code_calls'], 1)
        self.assertEqual(m['mcp_duration_sum_ms'], 100)
        self.assertIsNone(m['estimated_cost_usd'])

    def test_summary_keeps_pending_and_distinguishes_metrics(self):
        summary_spec = importlib.util.spec_from_file_location(
            'summary', Path(__file__).with_name('summarize_api_baseline.py'))
        summary_module = importlib.util.module_from_spec(summary_spec)
        summary_spec.loader.exec_module(summary_module)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            baseline.save(root / 'run-config.json', {'ids': [1, 2, 3]})
            r = root / 'scenario_1'
            (r / 'reports').mkdir(parents=True)
            baseline.save(r / 'result.json', {'status': 'completed', 'answer': 'x', 'evaluation_exit_code': 0,
                                             'strict_text_exact_match': False})
            baseline.save(r / 'reports/_aggregate.json',
                          {'results': [{'scenario_id': '1', 'score': {'passed': True, 'score': 1.0}}]})
            (root / 'scenario_2').mkdir()
            baseline.save(root / 'scenario_2/started.json', {})
            summary = summary_module.summarize(root)
            self.assertEqual(summary['planned'], 3)
            self.assertEqual(summary['status_counts'], {'completed': 1, 'running': 1, 'pending': 1})
            self.assertEqual(summary['scored'], 1)
            self.assertEqual(summary['evaluator_passed'], 1)
            self.assertEqual(summary['strict_text_passed'], 0)
            self.assertEqual(summary['strict_text_scored'], 1)
            baseline.save(r / 'reports/_aggregate.json',
                          {'results': [{'scenario_id': '999', 'score': {'passed': True, 'score': 1.0}}]})
            self.assertEqual(summary_module.summarize(root)['scored'], 0)
            (r / 'reports/_aggregate.json').write_text('{')
            self.assertEqual(summary_module.summarize(root)['scored'], 0)


if __name__ == '__main__':
    unittest.main()
