#!/usr/bin/env python3
"""本机 Docker 验收包装：代码保留在 workspace，运行快照放本地磁盘。"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import uuid

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from prepare_runtime import write_json
from run_all import named


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime-dir', type=Path, default=Path('/tmp/hicache-l1-runtime'))
    p.add_argument('--model-dir', type=Path, default=Path('/state/partition/hdwang/models/Qwen3.5-35B-A3B-FP8'))
    p.add_argument('--model', default='Qwen/Qwen3.5-35B-A3B-FP8')
    p.add_argument('--image', default='lmsysorg/sglang:dev')
    p.add_argument('--gpus', default='2,3')
    p.add_argument('--run-id')
    args, extra = p.parse_known_args()
    if extra[:1] == ['--']:
        extra = extra[1:]
    if any(arg.split('=')[0] in ('--model-dir','--data-dir','--run-id','--tp','--model') for arg in extra):
        p.error('模型/TP/路径/运行编号由包装脚本管理')
    run_id = named(args.run_id or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid.uuid4().hex[:8])
    gpu_ids = args.gpus.split(',')
    if len(gpu_ids) not in (2,4) or len(set(gpu_ids)) != len(gpu_ids) or any(not x.isdigit() for x in gpu_ids):
        p.error('--gpus 需 2/4 个不同的物理 GPU 编号')
    image_info = json.loads(subprocess.check_output(['docker','image','inspect',args.image],text=True))[0]
    image_id = image_info['Id']
    gpu_csv = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu','--format=csv,nounits'],text=True)
    gpus = list(csv.DictReader(gpu_csv.splitlines(), skipinitialspace=True))
    selected = [g for g in gpus if g['index'] in gpu_ids]
    if len(selected) != len(gpu_ids) or any(float(g['memory.used [MiB]']) > 512 or float(g['utilization.gpu [%]']) > 0 for g in selected):
        raise RuntimeError(f'选定 GPU 不可见或非空闲：{selected}')
    runtime = args.runtime_dir.expanduser().resolve()
    model = args.model_dir.expanduser().resolve()
    if not (model/'config.json').is_file():
        raise ValueError('本机模型目录缺少 config.json')
    result = runtime/'data/results'/run_id
    archive = PROJECT/'results/native-l1'/run_id
    if result.exists() or archive.exists():
        raise FileExistsError(f'运行编号已存在，拒绝覆盖：{run_id}')
    task = runtime/'tasks'/run_id
    task.mkdir(parents=True, exist_ok=False)
    code = task/'project'
    shutil.copytree(PROJECT, code, ignore=shutil.ignore_patterns('.git','results','.cache','.venv','__pycache__','*.pyc'))
    (runtime/'data').mkdir(exist_ok=True)
    cidfile = task/'container.id'
    command = ['docker','run','--rm','--pull','never','--name','qwen35-l1-'+run_id,
               '--cidfile',str(cidfile),'--gpus',f'"device={args.gpus}"','--ipc=host',
               '--user',f'{os.getuid()}:{os.getgid()}',
               '--mount',f'type=bind,src={code},dst=/experiment,readonly',
               '--mount',f'type=bind,src={runtime / "data"},dst=/data',
               '--mount',f'type=bind,src={model},dst=/models/model,readonly',
               '--mount','type=bind,src=/etc/ssl/certs/ca-certificates.crt,dst=/run/host-ca.pem,readonly',
               '--env','SSL_CERT_FILE=/run/host-ca.pem','--env','REQUESTS_CA_BUNDLE=/run/host-ca.pem',
               '--env','PIP_CERT=/run/host-ca.pem','--env','PYTHONUNBUFFERED=1',
               '--env',f'L1_IMAGE_REFERENCE={image_id}',
               '--workdir','/experiment','--entrypoint','bash',image_id,'run_l1.sh',
               '--model',args.model,'--model-dir','/models/model','--tp',str(len(gpu_ids)),
               '--data-dir','/data','--run-id',run_id,*extra]
    provenance = dict(image_id=image_id, repo_digests=image_info.get('RepoDigests'), image_created=image_info['Created'],
                      physical_gpus=selected, command=command,
                      git_commit=subprocess.check_output(['git','-C',str(PROJECT),'rev-parse','HEAD'],text=True).strip(),
                      git_status=subprocess.check_output(['git','-C',str(PROJECT),'status','--porcelain'],text=True),
                      run_id=run_id, runtime=str(runtime), archive=str(archive))
    write_json(task/'outer.json',provenance)
    process = None
    old_handlers = {}
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    try:
        for sig in (signal.SIGTERM,signal.SIGINT):
            old_handlers[sig] = signal.signal(sig,interrupt)
        with (task/'console.log').open('w',buffering=1) as log:
            process = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in process.stdout:
                print(line,end='',flush=True)
                log.write(line)
            status = process.wait()
    except KeyboardInterrupt:
        status = 130
    finally:
        for sig in old_handlers:
            signal.signal(sig,signal.SIG_IGN)
        if cidfile.exists():
            cid = cidfile.read_text().strip()
            if not re.fullmatch('[a-f0-9]{64}',cid):
                raise RuntimeError('本次容器 ID 格式异常')
            # --rm may already have removed it. Stop only our exact container ID.
            found = subprocess.run(['docker','inspect',cid],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            if found.returncode == 0:
                subprocess.run(['docker','stop','--time','30',cid],check=True,timeout=45)
        if process is not None:
            process.wait(timeout=45)
        archive.parent.mkdir(parents=True,exist_ok=True)
        if result.exists():
            shutil.copytree(result,archive)
        else:
            archive.mkdir()
        shutil.copyfile(task/'outer.json',archive/'outer.json')
        if (task/'console.log').exists():
            shutil.copyfile(task/'console.log',archive/'console.log')
        for sig,handler in old_handlers.items():
            signal.signal(sig,handler)
    print(f'宿主归档：{archive}',flush=True)
    return status


if __name__ == '__main__':
    sys.exit(main())
