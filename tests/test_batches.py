"""合批实验的容量、调度和证据归属。这些回归使用 CPU。"""
import argparse
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from hicache.batches import BATCH_FIELDS, independent_inputs, measure, run_batches, verify_batch
from hicache.runner import Job


class Batches(unittest.TestCase):
    def test_capacity_and_graph_use_requested_batch_sizes(self):
        opts = dict(experiment='qwen35-08b', runtime='native', run_id='batch-cpu', batch_sizes=[4],
                    chunked_prefill_size=32768)
        job = Job(argparse.Namespace(**opts), environ={})
        server = job.resolution['server']
        self.assertGreaterEqual(server['max-total-tokens'], 4 * (8192 + 1024 + 1))
        self.assertEqual(server['max-running-requests'], 4)
        self.assertTrue({32768, 4096, 1024} <= set(server['cuda-graph-bs-prefill']))
        self.assertNotIn(9216, server['cuda-graph-bs-prefill'])
        with self.assertRaisesRegex(ValueError, '整批 KV'):
            Job(argparse.Namespace(**opts, max_total_tokens=32768), environ={})

    def test_inputs_rebuild_across_suffixes_without_any_shared_prefix(self):
        cases = [dict(prefix=[10, 12]*4, suffix=[11]*s) for s in (2, 4)]
        manifest = dict(prefix_unit=[10, 12], cases=[{}, {}])
        tokenizer = Mock(all_special_ids=[0], get_vocab=lambda: dict(a=0, b=3, c=4))
        inputs = independent_inputs(tokenizer, cases, manifest, 4)
        self.assertEqual(manifest['batch_first_tokens'], [10, 12, 3, 4])
        self.assertEqual([c['prefix'] for c in inputs[0]], [c['prefix'] for c in inputs[1]])
        self.assertEqual(len(set(manifest['cases'][0]['member_sha256'])), 4)

    def test_one_http_envelope_can_still_split_and_response_order_is_irrelevant(self):
        cases = [dict(prefix=[i]*8, suffix=[7]*2) for i in (4, 5)]
        client = Mock(environment=None, profile_dir=None, prefill_graph='breakable')
        client.rank_metrics.tp = 1
        client.rank_metrics.chunk = 32
        client.rank_metrics.finish.return_value = dict(prefill_forward_gpu_ms=3, prefill_forward_passes=2)
        client.rank_metrics.last_deltas = {0: dict(passes=2, graph_passes=2)}
        client.wait_cache.return_value = dict(device_tokens=0, host_hit_tokens=0, host_backed_tokens=0)
        def response(i):
            return dict(output_ids=[i], meta_info=dict(
                id=str(i), prompt_tokens=10, completion_tokens=1, cached_tokens=0, num_retractions=0,
                first_token_latency=.01, e2e_latency=.02, queue_time=.001, finish_reason=dict(type='length')))
        with tempfile.TemporaryDirectory() as root:
            log = Path(root)/'server.log'
            log.touch()
            def generate(*args, **kwargs):
                with log.open('a') as f:
                    f.write('Prefill batch, #new-seq: 1, #new-token: 10,\n' * 2)
                return [response(2), response(1)], 10., ['1', '2']
            client.generate.side_effect = generate
            row, errors = measure(client, cases, 'cold', None, log, 'measure-batch')
        self.assertEqual([m['output'] for m in row['members']], [[1], [2]])
        self.assertEqual(row['forwards'], [(1, 10), (1, 10)])
        self.assertIsNone(row['single_forward_gpu_ms'])
        self.assertIn('预期一次', errors[0])
        client.generate.assert_called_once()
        self.assertEqual(client.rank_metrics.finish.call_args.kwargs['observed_passes'], 2)

    def test_each_requested_batch_is_submitted_once_and_sizes_rotate(self):
        args = argparse.Namespace(groups=['cold', 'l1'], batch_sizes=[1, 2, 4], repeats=2, max_attempts=2,
                                  warmup_rounds=1, prefix_reuse=True)
        inputs = [[dict(prefix=[i]*8, suffix=[7]*2) for i in range(4)]]
        cached = object()
        calls = []
        def sample(client, cases, group, baseline, log, stage):
            self.assertIs(baseline, cached if group == 'l1' else None)
            size = len(cases)
            calls.append((group, stage, size))
            return dict(request_id=stage, forwards=[(size, size*(2 if group == 'l1' else 10))],
                        members=[dict(output=[c['prefix'][0]]) for c in cases],
                        prefill_forward_gpu_ms=2, single_forward_gpu_ms=2), []
        with patch('hicache.batches.measure', side_effect=sample), patch(
                'hicache.batches.prepare_members', return_value=cached) as prepare:
            stream = io.StringIO()
            writer = csv.DictWriter(stream, fieldnames=BATCH_FIELDS)
            writer.writeheader()
            run_batches(Mock(), inputs, args, writer, stream, None)
        prepare.assert_called_once()
        self.assertEqual(len(calls), 2*3*(1+2))
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(len(rows), 2*3*2)
        self.assertEqual([size for group,stage,size in calls if group == 'cold' and stage == 'measure-batch'],
                         [2,4,1,4,1,2])
        self.assertTrue(all(float(r['single_forward_gpu_ms']) == 2 for r in rows))

    def test_window_time_cannot_be_multiplied_by_request_count(self):
        def record(passes, seconds):
            after = dict(passes=passes, graph_passes=passes, seconds=seconds, compute=4, input=4,
                         device=16, host=0, storage=0)
            return dict(tp=1, before={'0': dict.fromkeys(after, 0)}, after={'0': after},
                        expected=dict(chunk=32, state={}, hierarchical=False))
        records = dict(joint=record(1, .003))
        members = json.dumps([dict(id=str(i), device_hits=8) for i in range(2)])
        row = dict(prefix_length=8, suffix_length=2, batch_size=2, group='l1', request_id='joint',
                   members=members, forwards='[[2,4]]', prefill_forward_gpu_ms=3, single_forward_gpu_ms=3)
        verify_batch(row, records, 'breakable')
        with self.assertRaisesRegex(RuntimeError, 'GPU 指标'):
            verify_batch(row | dict(prefill_forward_gpu_ms=6), records, 'breakable')
