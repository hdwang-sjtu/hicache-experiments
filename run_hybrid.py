#!/usr/bin/env python3
"""Qwen3.5 FULL+MAMBA Cold/L1/L2 实验；当前验收范围 TP=PP=DP=1。"""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics

from run_experiment import Client, TEXT, make_cases, positive_length, parse_forward_metric, validate
from prepare_runtime import write_json


def metrics(text):
    names = {'sglang:load_back_tokens_total': 'tokens',
             'sglang:load_back_bytes_total': 'bytes',
             'sglang:load_back_duration_seconds_sum': 'seconds'}
    result = {}
    for line in text.splitlines():
        m = re.fullmatch(r'([\w:]+)(?:\{(.*)\})?\s+(\S+)', line)
        if not m or m[1] not in names:
            continue
        labels = dict(re.findall(r'(\w+)="([^"]*)"', m[2] or ''))
        if any(labels.get(k) != '0' for k in ('tp_rank', 'pp_rank', 'dp_rank')):
            raise ValueError('混合缓存实验目前只接受单 rank 指标')
        key = names[m[1]]
        if key == 'tokens':
            key = labels.get('pool', '') + '_tokens'
        value = float(m[3])
        if key in result or not math.isfinite(value) or value < 0:
            raise ValueError('重复或无效指标：' + key)
        result[key] = value
    for key in ('kv_tokens', 'mamba_tokens', 'bytes', 'seconds'):
        if key not in result:
            raise ValueError('缺少指标：' + key)
    result['forward_ms'] = parse_forward_metric(text)
    return result


def check_state(state, group, p):
    expected = {'cold': (0, 0, 0, 0), 'l1': (p, p, 1, 1), 'l2': (0, p, 0, 1)}[group]
    actual = tuple(state.get(k) for k in ('device_tokens', 'host_backed_tokens',
                                         'mamba_device_states', 'mamba_host_states'))
    if actual != expected or (group != 'cold' and not state['backup_complete']):
        raise ValueError(f'{group} 起点不是完整的混合缓存状态：{state}')
    if group == 'l2' and state.get('host_hit_tokens') != p:
        raise ValueError('L2 前缀长度不符')


def check_transfer(delta, state, group, p):
    if group == 'l2':
        # 上游可能恢复树 checkpoint 及请求 CoW 副本；必须实际搬运状态。
        if delta['kv_tokens'] != p or delta['mamba_tokens'] not in (1, 2):
            raise ValueError(f'L2 没有恢复完整 KV/状态：{delta}')
        expected = p * state['kv_bytes_per_token'] + delta['mamba_tokens'] * state['mamba_state_bytes']
        if delta['bytes'] != expected or delta['seconds'] <= 0:
            raise ValueError(f'L2 搬运字节/耗时不符：{delta}; expected_bytes={expected}')
    elif any(delta[k] != 0 for k in ('kv_tokens', 'mamba_tokens', 'bytes', 'seconds')):
        raise ValueError(f'{group} 出现了意外 CPU 恢复：{delta}')
    if delta['forward_ms'] <= 0:
        raise ValueError('没有有效 GPU forward 计时')


def validate_lengths(args, context=8192):
    if any(p % 256 for p in args.prefix_lengths):
        raise ValueError('P 需按 256 对齐，以保留精确的线性状态 checkpoint')
    if max(args.prefix_lengths) + max(args.suffix_lengths) + 1 > context:
        raise ValueError(f'P+S+1 超过上下文 {context}')


def run(args):
    from transformers import AutoTokenizer
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=False)
    config = dict(status='running', arguments=vars(args))
    rows = []
    write_json(root/'config.json', config)
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        cases = make_cases(tokenizer, args.prefix_lengths, args.suffix_lengths, TEXT)
        write_json(root/'inputs.json', cases)
        with (root/'responses.jsonl').open('w', buffering=1) as events:
            client = Client(args.base_url, args.timeout, events)
            client.hicache = True
            info, _ = client.request('/server_info')
            config['server_info'] = info
            for k, v in dict(tp_size=1, pp_size=1, dp_size=1, max_running_requests=1,
                             enable_hierarchical_cache=True, enable_hicache_experiment=True,
                             hicache_write_policy='write_through').items():
                if info.get(k) != v:
                    raise ValueError(f'服务必须设置 {k}={v}')
            if info.get('speculative_algorithm') or info.get('hicache_storage_backend'):
                raise ValueError('实验需关闭推测解码和 L3')
            validate_lengths(args, info['context_length'])
            for case in cases:
                p, s = len(case['prefix']), len(case['suffix'])
                if p % 256 or p+s+1 > info['context_length']:
                    raise ValueError('P 需按 256 对齐，且 P+S+1 不得超过上下文')
                reference = None
                # 一轮 warmup 后才记录正式样本；每一组都重新清空和准备。
                for iteration in range(args.repeats+1):
                    for group in ('cold', 'l1', 'l2'):
                        row = dict(case=case['id'], group=group, repeat=iteration,
                                   prefix_length=p, suffix_length=s, valid=False)
                        try:
                            client.flush()
                            if group != 'cold':
                                response, _, _ = client.generate(case['prefix'], 1, 'prepare_prefix')
                                errors, _ = validate(response, p, 0, 1, 'cold')
                                if errors: raise ValueError('; '.join(errors))
                            state = client.wait_cache(case['prefix'])
                            if group == 'l2':
                                check_state(state, 'l1', p)
                                state = client.wait_cache(case['prefix'], demote=True)
                            check_state(state, group, p)
                            before = metrics(client.request('/metrics', parse_json=False)[0])
                            response, elapsed, rid = client.generate(case['prefix']+case['suffix'], 1,
                                                                    'warmup' if iteration == 0 else 'measure')
                            client.wait_cache(case['prefix'])
                            after = metrics(client.request('/metrics', parse_json=False)[0])
                            delta = {k:after[k]-before[k] for k in before}
                            errors, hits = validate(response, p, s, 1, group)
                            if errors: raise ValueError('; '.join(errors))
                            check_transfer(delta, state, group, p)
                            output = response.get('output_ids')
                            if not isinstance(output, list) or len(output) != 1:
                                raise ValueError('服务未返回输出 token')
                            if reference is None: reference = output
                            if output != reference: raise ValueError('Cold/L1/L2 输出 token 不一致')
                            row.update(valid=True, request_id=rid, client_latency_ms=elapsed,
                                       forward_gpu_ms=delta['forward_ms'], load_ms=delta['seconds']*1000,
                                       kv_load_tokens=delta['kv_tokens'], mamba_load_states=delta['mamba_tokens'],
                                       load_bytes=delta['bytes'], output_ids=output, before=state,
                                       device_tokens=hits['device'], host_tokens=hits['host'])
                        except Exception as exc:
                            row['error'] = str(exc)
                            raise
                        finally:
                            with (root/'attempts.jsonl').open('a') as f:
                                f.write(json.dumps(row, ensure_ascii=False)+'\n')
                            if iteration: rows.append(row)
                        print(f"{case['id']} {group} {iteration}/{args.repeats}: {row['client_latency_ms']:.2f} ms", flush=True)
        config['status'] = 'complete'
    except BaseException as exc:
        config.update(status='failed', error=str(exc))
        raise
    finally:
        write_json(root/'config.json', config)
        if rows:
            keys = sorted(set().union(*(row.keys() for row in rows)))
            with (root/'samples.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
        summaries=[]
        for case in sorted({r['case'] for r in rows}):
            for group in ('cold','l1','l2'):
                valid=[r for r in rows if r['case']==case and r['group']==group and r['valid']]
                if valid:
                    summaries.append(dict(case=case,group=group,valid=len(valid),
                                          client_median_ms=statistics.median(r['client_latency_ms'] for r in valid),
                                          forward_median_ms=statistics.median(r['forward_gpu_ms'] for r in valid),
                                          load_median_ms=statistics.median(r['load_ms'] for r in valid)))
        if summaries:
            with (root/'summary.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
            if not args.no_plot:
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                fig,ax=plt.subplots(figsize=(max(7,len(summaries)),4))
                ax.bar([r['case']+'\n'+r['group'] for r in summaries],[r['client_median_ms'] for r in summaries])
                ax.set_ylabel('Client latency median (ms)');fig.tight_layout();fig.savefig(root/'latency.png');plt.close(fig)
    return 0


def build_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-url',default='http://127.0.0.1:39081')
    p.add_argument('--tokenizer',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--prefix-lengths',type=positive_length,nargs='+',default=[2048])
    p.add_argument('--suffix-lengths',type=positive_length,nargs='+',default=[128])
    p.add_argument('--repeats',type=positive_length,default=3)
    p.add_argument('--timeout',type=positive_length,default=600)
    p.add_argument('--no-plot',action='store_true')
    return p


def main():
    return run(build_parser().parse_args())


if __name__=='__main__':
    raise SystemExit(main())
