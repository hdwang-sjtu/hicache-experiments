#!/usr/bin/env python3
"""容器内总控：使用已准备的本地模型和配套源码运行混合缓存实验。"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request
import uuid

from prepare_runtime import write_json
from run_hybrid import build_parser, validate_lengths


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',required=True)
    p.add_argument('--source-dir',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--ready-timeout',type=int,default=900)
    args,extra=p.parse_known_args()
    validate_lengths(build_parser().parse_args(['--tokenizer',args.model_dir,
                     '--output-dir',str(Path(args.output_dir)/'samples'),*extra]))
    root=Path(args.output_dir);root.mkdir(parents=True,exist_ok=False)
    identity='hybrid-'+uuid.uuid4().hex
    env=dict(os.environ, PYTHONPATH=str(Path(args.source_dir)/'python'),
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND='python',SGLANG_ENABLE_METRICS_DEVICE_TIMER='1')
    command=[sys.executable,'-m','sglang.launch_server','--model-path',args.model_dir,
             '--served-model-name',identity,'--host','127.0.0.1','--port','39081',
             '--tp-size','1','--max-running-requests','1','--context-length','8192',
             '--max-total-tokens','16384','--mem-fraction-static','0.92',
             '--chunked-prefill-size','8192','--page-size','1',
             '--dtype','bfloat16','--kv-cache-dtype','bfloat16','--random-seed','0',
             '--disable-cuda-graph','--enable-metrics','--return-output-ids',
             '--mamba-radix-cache-strategy','extra_buffer','--mamba-track-interval','256',
             '--max-mamba-cache-size','32','--enable-hierarchical-cache','--enable-hicache-experiment',
             '--hicache-host-memory-mode','cache','--hicache-write-policy','write_through',
             '--hicache-size','2','--hicache-io-backend','kernel','--hicache-mem-layout','page_first']
    state=dict(status='running',phase='starting_server',server_command=command,identity=identity)
    write_json(root/'run.json',state)
    server=driver=None
    def interrupted(sig,frame): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    try:
        with (root/'server.log').open('w') as log:
            server=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        deadline=time.monotonic()+args.ready_timeout
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while True:
            if server.poll() is not None: raise RuntimeError('服务启动失败，见 server.log')
            if time.monotonic()>deadline: raise TimeoutError('服务就绪超时')
            try:
                with opener.open('http://127.0.0.1:39081/health',timeout=2) as response:
                    assert response.status==200
                with opener.open('http://127.0.0.1:39081/server_info',timeout=2) as response:
                    info=json.load(response)
                if info['served_model_name']!=identity: raise ValueError('服务身份不符')
                write_json(root/'server-info.json',info)
                break
            except (OSError,TimeoutError): time.sleep(1)
        state['phase']='testing';write_json(root/'run.json',state)
        driver=subprocess.Popen([sys.executable,str(Path(__file__).with_name('run_hybrid.py')),
                                 '--tokenizer',args.model_dir,'--output-dir',str(root/'samples'),*extra],
                                env=env,start_new_session=True)
        while driver.poll() is None:
            if server.poll() is not None: raise RuntimeError('采样期间服务退出')
            time.sleep(.2)
        if driver.returncode: raise RuntimeError('Driver 验收失败')
        assert json.loads((root/'samples/config.json').read_text())['status']=='complete'
        state.update(status='complete',phase='finished')
    except BaseException as exc:
        state.update(status='failed',error=str(exc))
        raise
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        for proc in (driver,server):
            if proc is not None:
                try: os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError: pass
                try: proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        write_json(root/'run.json',state)


if __name__=='__main__': main()
