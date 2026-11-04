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


def metrics(tp, seconds=1, passes=1, compute=2048, cached=0, ep=1):
    values = dict(seconds=seconds, passes=passes, compute=compute, input=compute, device=cached, host=0, storage=0)
    return '\n'.join(f'{name}{{tp_rank="{rank}",pp_rank="0",moe_ep_rank="{rank if ep == tp else 0}",{label}="{value}"}} {values[key]}'
                     for rank in range(tp) for (name, label, value), key in l1.METRICS.items())


class MetricsTests(unittest.TestCase):
    def test_chunked_counts_and_delayed_rank_do_not_relax_l1(self):
        for tp in (2, 4):
            before = l1.parse_metrics(metrics(tp, ep=tp), tp, tp)
            complete = metrics(tp, 2, 5, 2048 + 131072, 0, ep=tp)
            after = l1.parse_metrics(complete, tp, tp)
            self.assertEqual(l1.metric_delta(before, after, 131072, 0,
                                            expected_passes=4)[0]['passes'], 4)
            with self.assertRaises(RuntimeError):
                l1.metric_delta(before, after, 131072, 0)
            for passes, compute, cached in [(6, 2048 + 131072, 0), (5, 2048 + 131328, 0),
                                            (5, 2048 + 131072, 256)]:
                with self.subTest(tp=tp, passes=passes, compute=compute, cached=cached), self.assertRaises(RuntimeError):
                    l1.metric_delta(before, l1.parse_metrics(metrics(tp, 2, passes, compute, cached, tp), tp, tp),
                                    131072, 0, expected_passes=4)
            late = metrics(tp, 1.5, 4, 2048 + 98304, 0, tp)
            label = f'tp_rank="{tp - 1}"'
            partial = '\n'.join([line for line in complete.splitlines() if label not in line]
                                + [line for line in late.splitlines() if label in line])
            sequence = iter([partial, complete, complete])
            fetch = Mock(side_effect=lambda: next(sequence, complete))
            settled = l1.settle_metrics(fetch, tp, 1, before, 131072, 0, expected_passes=4,
                                       ep=tp, stable_seconds=.001, poll=.002)
            self.assertEqual(settled, after)
            self.assertGreaterEqual(fetch.call_count, 3)

    def test_ep2_ep4_rank_mapping_and_late_metrics(self):
        for tp in (2, 4):
            old = metrics(tp, ep=tp)
            before = l1.parse_metrics(old, tp, tp)
            updated = metrics(tp, 1.03, 2, 2176, 2048, ep=tp)
            delayed_rank = f'tp_rank="{tp - 1}"'
            partial = '\n'.join([line for line in updated.splitlines() if delayed_rank not in line]
                                + [line for line in old.splitlines() if delayed_rank in line])
            # Counters can arrive before the last rank's CUDA event is published.
            late_time = updated.replace(f'moe_ep_rank="{tp - 1}",category="extend"}} 1.03',
                                        f'moe_ep_rank="{tp - 1}",category="extend"}} 1')
            sequence = iter([old, partial, late_time, updated, updated])
            fetch = Mock(side_effect=lambda: next(sequence, updated))
            after = l1.settle_metrics(fetch, tp, 1, before, 128, 2048,
                                      stable_seconds=.001, poll=.002, ep=tp)
            self.assertGreaterEqual(fetch.call_count, 5)
            delta = l1.metric_delta(before, after, 128, 2048)
            self.assertAlmostEqual(max(v['seconds'] * 1000 for v in delta.values()), 30)
            for bad in (metrics(tp), updated.replace('moe_ep_rank="1"', 'moe_ep_rank="0"'),
                        updated.replace('moe_ep_rank="0",', ''),
                        updated.replace('pp_rank="0"', 'pp_rank="1"')):
                with self.assertRaises(RuntimeError):
                    l1.parse_metrics(bad, tp, tp)
            with self.assertRaises(RuntimeError):
                l1.parse_metrics(updated, tp)
            with self.assertRaises(l1.PendingMetrics):
                l1.parse_metrics('\n'.join(line for line in updated.splitlines()
                                          if 'tp_rank="1"' not in line), tp, tp)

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
        for tp, ep in ((2, 1), (2, 2), (4, 1), (4, 4)):
            before = l1.parse_metrics(metrics(tp, ep=ep), tp, ep)
            for after in [metrics(tp, 1.03, 2, 2240, 2048, ep),
                          metrics(tp, 1.03, 3, 2176, 2048, ep),
                          metrics(tp, .5, 2, 2176, 2048, ep)]:
                with self.subTest(tp=tp, ep=ep), self.assertRaises(RuntimeError):
                    l1.metric_delta(before, l1.parse_metrics(after, tp, ep), 128, 2048)

    def test_missing_metrics_timeout_not_http_fallback(self):
        with self.assertRaises(TimeoutError):
            l1.settle_metrics(lambda: metrics(1), 2, .01, stable_seconds=.001, poll=.002)


class CapacityTests(unittest.TestCase):
    def preview(self, *argv):
        output = io.StringIO()
        with patch('sys.stdout', new=output):
            self.assertEqual(l1.main(['--dry-run', *argv]), 0)
        return json.loads(output.getvalue())

    def test_chunk_budget_independent_of_context_and_suffix_stays_single(self):
        base = ['--prefix-lengths', '128k', '--suffix-lengths', '2048', '--repeats', '1']
        for chunk in (32768, 65536):
            result = self.preview(*base, '--chunked-prefill-size', str(chunk))
            self.assertEqual(result['context_length'], 135168)
            self.assertEqual(result['max_total_tokens'], 135168)
            self.assertEqual(result['chunked_prefill_size'], chunk)
            command = result['command']
            self.assertEqual(command[command.index('--chunked-prefill-size') + 1], str(chunk))
            self.assertEqual(command[command.index('--max-prefill-tokens') + 1], '135168')
        for bad in ('1024', '32769', '140k'):
            with self.subTest(chunk=bad), self.assertRaises(ValueError):
                self.preview(*base, '--chunked-prefill-size', bad)

    def test_defaults_cap_chunks_without_limiting_context(self):
        for argv, required, context, kv, chunk in (
            ([], 8705, 16384, 32768, 16384),
            (['--prefix-lengths', '16k', '--suffix-lengths', '128'], 16513, 18432, 32768, 18432),
            (['--prefix-lengths', '32k', '--suffix-lengths', '512'], 33281, 34816, 34816, 32768),
            (['--prefix-lengths', '128k', '--suffix-lengths', '2048'], 133121, 135168, 135168, 32768),
        ):
            with self.subTest(argv=argv):
                result = self.preview(*argv)
                self.assertEqual((result['required_tokens'], result['context_length'], result['max_total_tokens']),
                                 (required, context, kv))
                command = result['command']
                for flag in ('--context-length', '--max-prefill-tokens'):
                    self.assertEqual(command[command.index(flag) + 1], str(context))
                self.assertEqual(command[command.index('--chunked-prefill-size') + 1], str(chunk))
                self.assertEqual(result['chunked_prefill_size'], chunk)
                self.assertEqual(command[command.index('--max-total-tokens') + 1], str(kv))

    def test_default_matches_explicit_32k_and_suffix_requires_override(self):
        base = ['--prefix-lengths', '128k', '--suffix-lengths', '2048', '--run-id', 'chunk-default']
        self.assertEqual(self.preview(*base), self.preview(*base, '--chunked-prefill-size', '32k'))
        at_limit = self.preview('--prefix-lengths', '128k', '--suffix-lengths', '32k')
        self.assertEqual(at_limit['chunked_prefill_size'], 32768)
        oversized = ['--prefix-lengths', '128k', '--suffix-lengths', '32769']
        with self.assertRaisesRegex(ValueError, '显式增大 --chunked-prefill-size'):
            self.preview(*oversized)
        explicit = self.preview(*oversized, '--chunked-prefill-size', '64k')
        self.assertEqual(explicit['chunked_prefill_size'], 65536)

    def test_output_token_and_explicit_capacity_boundaries(self):
        # The prompt fits at 2176, but the one generated token still needs room.
        base = ['--prefix-lengths', '2048', '--suffix-lengths', '128']
        for flag in ('--context-length', '--max-total-tokens'):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, '2177'):
                self.preview(*base, flag, '2176')
        explicit = self.preview(*base, '--context-length', '2177', '--max-total-tokens', '2177')
        self.assertEqual(explicit['context_length'], 2177)
        self.assertEqual(explicit['max_total_tokens'], 2177)
        # Automatic round-up must not add a chunk when the requirement already aligns.
        aligned = self.preview('--prefix-lengths', '16k', '--suffix-lengths', '2047')
        self.assertEqual(aligned['context_length'], 18432)

    def test_actual_pool_capacity_and_resolved_topology(self):
        args = l1.parser().parse_args(['--run-id', 'check', '--tp', '2', '--ep', '2',
                                       '--prefix-lengths', '32k', '--suffix-lengths', '512'])
        required = l1.resolve_capacity(args)
        job = l1.L1Job(args)
        job.model = {'state_chunk_size': 64}
        info = dict(tp_size=2, ep_size=2, pp_size=1, dp_size=1, moe_dp_size=1, attn_dp_size=1,
                    dtype='bfloat16', kv_cache_dtype='bfloat16', context_length=34816,
                    chunked_prefill_size=32768, max_prefill_tokens=34816, max_total_tokens=34816,
                    enable_metrics=True, enable_metrics_for_all_schedulers=True, disable_cuda_graph=True,
                    disable_radix_cache=False, enable_hierarchical_cache=False,
                    mamba_radix_cache_strategy='extra_buffer', mamba_track_interval=256,
                    max_running_requests=1, page_size=1, max_total_num_tokens=required)
        with patch.object(job, 'phase'):
            # Actual capacity may be smaller than requested, but must cover this matrix.
            job.check_server(info)
            self.assertEqual(job.state['capacity']['actual_max_total_tokens'], required)
            self.assertEqual(job.state['parallelism'], dict(tp=2, ep=2, pp=1, dp=1))
            for capacity in (required - 1, None, str(required), True):
                with self.subTest(capacity=capacity), self.assertRaisesRegex(RuntimeError, 'KV token'):
                    job.check_server(dict(info, max_total_num_tokens=capacity))
            missing = dict(info)
            del missing['max_total_num_tokens']
            with self.assertRaisesRegex(RuntimeError, 'KV token'):
                job.check_server(missing)
            for key, value in [('ep_size', 1), ('moe_dp_size', 2), ('attn_dp_size', 2),
                               ('chunked_prefill_size', 16384), ('max_prefill_tokens', 16384)]:
                with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, key):
                    job.check_server(dict(info, **{key: value}))
            with self.assertRaisesRegex(RuntimeError, '动态 chunk'):
                job.check_server(dict(info, enable_dynamic_chunking=True))
            args.chunked_prefill_size = 16384
            job.check_server(dict(info, chunked_prefill_size=16384))
            self.assertEqual(job.state['capacity']['chunked_prefill_size'], 16384)

    def test_local_wrapper_forwards_ep_and_capacity_to_inner_preview(self):
        from scripts import run_l1_local as wrapper
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project, model, runtime = (root / name for name in ('project', 'model', 'runtime'))
            project.mkdir()
            model.mkdir()
            (model / 'config.json').write_text('{}')
            previews = []

            def read_command(command, **kwargs):
                if command[:3] == ['docker', 'image', 'inspect']:
                    return json.dumps([dict(Id='sha256:test', RepoDigests=[], Created='test')])
                if command[0] == 'nvidia-smi':
                    return ('index, uuid, name, memory.used [MiB], memory.total [MiB], utilization.gpu [%]\n'
                            '2, gpu-2, test, 0, 48000, 0\n3, gpu-3, test, 0, 48000, 0\n')
                if command[0] == 'git':
                    return 'test-commit\n' if 'rev-parse' in command else ''
                raise AssertionError(command)

            def docker_run(command, **kwargs):
                inner = command[command.index('run_l1.sh') + 1:]
                output = io.StringIO()
                with patch('sys.stdout', new=output):
                    self.assertEqual(l1.main(inner), 0)
                previews.append(json.loads(output.getvalue()))
                return SimpleNamespace(stdout=io.StringIO(output.getvalue()), wait=lambda **kw: 0)

            argv = ['run_l1_local.py', '--runtime-dir', str(runtime), '--model-dir', str(model),
                    '--run-id', 'forwarding', '--', '--ep', '2', '--prefix-lengths', '32k',
                    '--suffix-lengths', '512', '--context-length', '36k', '--max-total-tokens', '40k',
                    '--chunked-prefill-size', '16k',
                    '--dry-run']
            with patch.object(wrapper, 'PROJECT', project), patch.object(sys, 'argv', argv), \
                 patch.object(wrapper.subprocess, 'check_output', side_effect=read_command), \
                 patch.object(wrapper.subprocess, 'Popen', side_effect=docker_run), \
                 patch('sys.stdout', new=io.StringIO()):
                self.assertEqual(wrapper.main(), 0)
            self.assertEqual(previews[0]['context_length'], 36864)
            self.assertEqual(previews[0]['max_total_tokens'], 40960)
            command = previews[0]['command']
            self.assertEqual(command[command.index('--ep-size') + 1], '2')
            self.assertEqual(command[command.index('--tp-size') + 1], '2')
            self.assertEqual(command[command.index('--chunked-prefill-size') + 1], '16384')


class ChunkedRequestTests(unittest.TestCase):
    def job(self):
        args = l1.parser().parse_args(['--run-id', 'chunk-test', '--chunked-prefill-size', '1024'])
        l1.resolve_capacity(args)
        job = l1.L1Job(args)
        job.rank_log = io.StringIO()
        job.rank_csv = io.StringIO()
        job.rank_writer = Mock()
        job.client = Mock()
        return job

    def test_default_32k_boundary_counts_actual_compute(self):
        job = self.job()
        job.args = l1.parser().parse_args(['--prefix-lengths', '32k', '--suffix-lengths', '512'])
        l1.resolve_capacity(job.args)
        before = l1.parse_metrics(metrics(2), 2)
        for compute, passes in ((32767, 1), (32768, 1), (32769, 2)):
            with self.subTest(compute=compute):
                job.client.generate.return_value = (
                    dict(meta_info=dict(id='cold', prompt_tokens=compute, completion_tokens=1,
                                        cached_tokens=0, num_retractions=0), output_ids=[42]), 50, 'cold')
                job.metrics = Mock(side_effect=[before, l1.parse_metrics(
                    metrics(2, 1.03, 1 + passes, 2048 + compute), 2)])
                job.request([0] * compute, 0, 'case:cold', allow_chunking=True)
                record = json.loads(job.rank_log.getvalue().splitlines()[-1])
                self.assertEqual(record['expected_passes'], passes)
                self.assertEqual(record['deltas']['0']['compute'], compute)

    def test_cold_counts_partial_last_chunk(self):
        job = self.job()
        before = l1.parse_metrics(metrics(2), 2)
        job.client.generate.return_value = (
            dict(meta_info=dict(id='cold', prompt_tokens=2176, completion_tokens=1,
                                cached_tokens=0, num_retractions=0), output_ids=[42]), 50, 'cold')
        job.metrics = Mock(side_effect=[before, l1.parse_metrics(metrics(2, 1.03, 4, 4224), 2)])
        job.request([0] * 2176, 0, 'case:cold', allow_chunking=True)
        record = json.loads(job.rank_log.getvalue())
        self.assertEqual(record['expected_passes'], 3)
        self.assertEqual(record['deltas']['0']['compute'], 2176)

    def test_preparation_multiple_forwards_but_formal_l1_rejects_extra(self):
        job = self.job()
        before = l1.parse_metrics(metrics(2), 2)
        response = dict(meta_info=dict(id='test', prompt_tokens=2048, completion_tokens=1,
                                      cached_tokens=0, num_retractions=0), output_ids=[42])
        job.client.generate.return_value = (response, 50, 'test')
        job.metrics = Mock(side_effect=[before, l1.parse_metrics(metrics(2, 1.03, 3, 4096), 2)])
        job.request([0] * 2048, 0, 'case:prepare', allow_chunking=True)
        self.assertEqual(json.loads(job.rank_log.getvalue())['expected_passes'], 2)
        self.assertEqual(job.metrics.call_args.kwargs['expected_passes'], 2)
        job.metrics = Mock(side_effect=[before, l1.parse_metrics(metrics(2, 1.03, 3, 2176, 2048), 2)])
        with self.assertRaisesRegex(RuntimeError, 'passes'):
            job.request([0] * 2176, 2048, 'case:measure:1')
        self.assertEqual(job.metrics.call_args.kwargs['expected_passes'], 1)
        job.client.generate.reset_mock()
        with self.assertRaisesRegex(RuntimeError, '超过 chunk'):
            job.request([0] * 4096, 2048, 'case:measure:1')
        job.client.generate.assert_not_called()

    def test_sample_only_allows_chunking_for_prefix_preparation(self):
        job = self.job()
        job.request = Mock(return_value=('response', 1, 'rid', 2))
        prefix, suffix = [1] * 2048, [2] * 128
        job.sample(dict(prefix=prefix, suffix=suffix), 'case:measure:1')
        calls = job.request.call_args_list
        self.assertEqual(calls[0].args, (prefix, 0, 'case:measure:1:prepare'))
        self.assertEqual(calls[0].kwargs, dict(allow_chunking=True))
        self.assertEqual(calls[1].args, (prefix + suffix, len(prefix), 'case:measure:1'))
        self.assertEqual(calls[1].kwargs, {})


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
            with patch('sys.stdout', new=io.StringIO()), \
                 patch.object(l1, 'dependencies', side_effect=AssertionError('dry-run loaded dependencies')), \
                 patch.object(l1, 'resolve_model', side_effect=AssertionError('dry-run accessed model')), \
                 patch.object(l1.subprocess, 'Popen', side_effect=AssertionError('dry-run started process')):
                self.assertEqual(l1.main(['--dry-run', '--data-dir', temp, '--ep', '2',
                                         '--prefix-lengths', '32k', '--suffix-lengths', '512']), 0)
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_ep_launch_and_invalid_topology(self):
        output = io.StringIO()
        with patch('sys.stdout', new=output):
            self.assertEqual(l1.main(['--tp', '2', '--ep', '2', '--dry-run']), 0)
        command = json.loads(output.getvalue())['command']
        self.assertEqual(command[command.index('--ep-size') + 1], '2')
        with self.assertRaisesRegex(ValueError, 'EP=TP'):
            l1.main(['--tp', '2', '--ep', '4', '--dry-run'])
        with self.assertRaisesRegex(ValueError, 'EP=TP'):
            l1.main(['--tp', '4', '--ep', '2', '--dry-run'])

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
