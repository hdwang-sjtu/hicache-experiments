import unittest

from run_hybrid import check_state, check_transfer, metrics, build_parser, validate_lengths


class HybridEvidence(unittest.TestCase):
    def test_invalid_checkpoint_or_context_fails_preflight(self):
        base=['--tokenizer','/model','--output-dir','/results']
        validate_lengths(build_parser().parse_args(base))
        for extra in (['--prefix-lengths','2047'],['--prefix-lengths','8192']):
            with self.assertRaises(ValueError): validate_lengths(build_parser().parse_args(base+extra))

    def state(self):
        return dict(device_tokens=0, host_backed_tokens=256, host_hit_tokens=256,
                    mamba_device_states=0, mamba_host_states=1, backup_complete=True,
                    kv_bytes_per_token=16, mamba_state_bytes=1024)

    def test_l2_requires_both_cpu_checkpoint_and_no_device_state(self):
        check_state(self.state(), 'l2', 256)
        for changed in ({'mamba_host_states': 0}, {'mamba_device_states': 1},
                        {'host_hit_tokens': 128}, {'backup_complete': False}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                check_state({**self.state(), **changed}, 'l2', 256)

    def test_l2_accounts_for_request_and_tree_state_copies(self):
        for copies in (1, 2):
            delta=dict(kv_tokens=256,mamba_tokens=copies,bytes=4096+1024*copies,seconds=.01,forward_ms=20)
            check_transfer(delta, self.state(), 'l2', 256)
            for changed in ({'mamba_tokens': 0}, {'bytes': 4096}, {'kv_tokens': 128}, {'seconds': 0}):
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    check_transfer({**delta,**changed},self.state(),'l2',256)

    def test_l1_rejects_hidden_state_reload(self):
        delta=dict(kv_tokens=0,mamba_tokens=1,bytes=1024,seconds=.01,forward_ms=20)
        with self.assertRaises(ValueError): check_transfer(delta,self.state(),'l1',256)

    def test_metrics_keep_mamba_and_reject_missing_duplicate_rank(self):
        labels='tp_rank="0",pp_rank="0",dp_rank="0"'
        text='\n'.join([
            f'sglang:load_back_tokens_total{{{labels},pool="kv"}} 256',
            f'sglang:load_back_tokens_total{{{labels},pool="mamba"}} 2',
            f'sglang:load_back_bytes_total{{{labels}}} 6144',
            f'sglang:load_back_duration_seconds_sum{{{labels}}} 0.01',
            'sglang:forward_execution_seconds_total{tp_rank="0",pp_rank="0",category="extend"} 0.02',
        ])
        self.assertEqual(metrics(text)['mamba_tokens'],2)
        for bad in (text.replace('pool="mamba"','pool="wrong"'),text+'\n'+text.splitlines()[0],
                    text.replace('tp_rank="0"','tp_rank="1"')):
            with self.assertRaises((ValueError,RuntimeError)): metrics(bad)


if __name__=='__main__': unittest.main()
