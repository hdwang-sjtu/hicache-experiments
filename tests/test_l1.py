import io
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

import run_l1 as l1


def metrics(tp, seconds=1, passes=1, compute=2048, cached=0):
    values = dict(seconds=seconds, passes=passes, compute=compute, input=compute, device=cached, host=0, storage=0)
    return '\n'.join(f'{name}{{tp_rank="{rank}",pp_rank="0",moe_ep_rank="0",{label}="{value}"}} {values[key]}'
                     for rank in range(tp) for (name, label, value), key in l1.METRICS.items())


class MetricsTests(unittest.TestCase):
    def test_tp2_tp4_deltas(self):
        for tp in (2, 4):
            before = l1.parse_metrics(metrics(tp), tp)
            after = l1.parse_metrics(metrics(tp, 1.03, 2, 2176, 2048), tp)
            delta = l1.metric_delta(before, after, 128, 2048)
            self.assertEqual(set(delta), set(range(tp)))
            self.assertAlmostEqual(max(v['seconds'] * 1000 for v in delta.values()), 30)

    def test_missing_rank_and_time(self):
        with self.assertRaises(l1.PendingMetrics):
            l1.parse_metrics(metrics(1), 2)
        with self.assertRaises(l1.PendingMetrics):
            l1.parse_metrics('\n'.join(s for s in metrics(2).splitlines() if 'forward_execution' not in s), 2)

    def test_duplicates_nan_wrong_rank(self):
        for bad in [metrics(2)+'\n'+metrics(2).splitlines()[0], metrics(2).replace('} 1\n', '} NaN\n'),
                    metrics(2).replace('pp_rank="0"', 'pp_rank="1"')]:
            with self.assertRaises(RuntimeError):
                l1.parse_metrics(bad, 2)

    def test_late_metrics_wait_until_all_ranks_publish(self):
        old = metrics(2)
        complete = metrics(2, 1.02, 2, 2176, 2048)
        rank_one_late = '\n'.join(s for s in complete.splitlines() if 'tp_rank="0"' in s) + '\n' + '\n'.join(s for s in old.splitlines() if 'tp_rank="1"' in s)
        sequence = iter([old, rank_one_late, complete, complete])
        seen = []
        def fetch():
            value = next(sequence, complete)
            seen.append(value)
            return value
        result = l1.settle_metrics(fetch, 2, 1, l1.parse_metrics(old, 2), 128, 2048,
                                   stable_seconds=.001, poll=.002)
        self.assertGreaterEqual(len(seen), 4)
        self.assertEqual(result, l1.parse_metrics(complete, 2))

    def test_recompute_extra_forward_reset_rejected(self):
        before = l1.parse_metrics(metrics(2), 2)
        for after in [metrics(2, 1.03, 2, 2240, 2048), metrics(2, 1.03, 3, 2176, 2048), metrics(2, .5, 2, 2176, 2048)]:
            with self.assertRaises(RuntimeError):
                l1.metric_delta(before, l1.parse_metrics(after, 2), 128, 2048)

    def test_missing_metrics_timeout_not_http_fallback(self):
        with self.assertRaises(TimeoutError):
            l1.settle_metrics(lambda: metrics(1), 2, .01, stable_seconds=.001, poll=.002)


class LifecycleTests(unittest.TestCase):
    def test_model_missing_shard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'config.json').write_text('{"quantization_config":{"quant_method":"fp8"}}')
            (root/'tokenizer.json').write_text('{}')
            (root/'model.safetensors.index.json').write_text('{"weight_map":{"x":"missing.safetensors"}}')
            with self.assertRaisesRegex(ValueError, '分片'):
                l1.inspect_model(root)

    def test_local_model_readonly_inspection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'config.json').write_text('{"quantization_config":{"quant_method":"fp8"}}')
            (root/'tokenizer.json').write_text('{}')
            header = json.dumps({'x': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}}).encode()
            (root/'model.safetensors').write_bytes(struct.pack('<Q', len(header)) + header + b'1234')
            before = {p.name: p.stat().st_mtime_ns for p in root.iterdir()}
            self.assertEqual(l1.inspect_model(root)['revision'], None)
            self.assertEqual(before, {p.name: p.stat().st_mtime_ns for p in root.iterdir()})

    def test_start_failure_and_interrupt_preserve_state_cleanup(self):
        for interrupt in (False, True):
            with tempfile.TemporaryDirectory() as temp:
                args = l1.parser().parse_args(['--data-dir', temp, '--run-id', 'failure', '--no-plot'])
                job = l1.L1Job(args)
                child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], start_new_session=True)
                def fail():
                    job.process = child
                    if interrupt:
                        raise l1.TaskInterrupted(signal.SIGTERM)
                    raise RuntimeError('synthetic startup failure')
                with patch.object(l1, 'dependencies', side_effect=lambda _: fail()):
                    self.assertEqual(job.run(), 143 if interrupt else 1)
                self.assertIsNotNone(child.poll())
                state = json.loads((job.root/'run.json').read_text())
                self.assertEqual(state['status'], 'interrupted' if interrupt else 'failed')
                self.assertTrue(state['service_cleaned'])
                self.assertTrue((job.root/'error.txt').exists())
                with self.assertRaises(FileExistsError):
                    l1.L1Job(args).run()

    def test_wait_ready_detects_server_exit(self):
        args = l1.parser().parse_args([])
        args.run_id = 'startup'
        job = l1.L1Job(args)
        child = subprocess.Popen([sys.executable, '-c', 'raise SystemExit(7)'], start_new_session=True)
        child.wait()
        job.process = child
        with self.assertRaisesRegex(RuntimeError, 'exit=7'):
            job.wait_ready(None)

    def test_response_recompute_output_and_identity(self):
        response = dict(output_ids=[7], meta_info=dict(id='r', prompt_tokens=2176, completion_tokens=1,
                        cached_tokens=2048, num_retractions=0, cached_tokens_details=dict(device=2048,host=0)))
        l1.validate_response(response, 2176, 2048, 'r')
        response['meta_info']['cached_tokens'] = 2047
        with self.assertRaises(RuntimeError):
            l1.validate_response(response, 2176, 2048, 'r')

    def test_dry_run_no_files(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch('sys.stdout', new=io.StringIO()):
                self.assertEqual(l1.main(['--dry-run', '--data-dir', temp]), 0)
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_download_revision_pinned_and_reused(self):
        with tempfile.TemporaryDirectory() as temp:
            args = l1.parser().parse_args(['--data-dir', temp])
            revision = 'a' * 40
            api = Mock()
            api.model_info.return_value = SimpleNamespace(sha=revision)
            prepared = dict(path=temp, reused=False)
            with patch.dict(sys.modules, huggingface_hub=SimpleNamespace(HfApi=lambda: api)), \
                 patch.object(l1, 'prepare_model', return_value=prepared) as download, \
                 patch.object(l1, 'inspect_model', return_value=dict(path=temp, revision=None)):
                first = l1.resolve_model(args)
                prepared['reused'] = True
                second = l1.resolve_model(args)
            self.assertEqual(first['revision'], revision)
            self.assertTrue(second['reused'])
            self.assertEqual(api.model_info.call_count, 1)
            self.assertEqual(download.call_args.args[2], revision)

    def test_failed_sample_can_be_summarized_without_fake_timing(self):
        with tempfile.TemporaryDirectory() as temp:
            args = l1.parser().parse_args(['--data-dir', temp, '--run-id', 'invalid'])
            job = l1.L1Job(args)
            job.root.mkdir(parents=True)
            job.rows = [dict(prefix_length=2048, suffix_length=128, group='l1', valid=False)]
            job.summarize()
            import csv
            with (job.root/'summary.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]['valid'], '0')
            self.assertEqual(rows[0]['median'], '')


if __name__ == '__main__':
    unittest.main()
