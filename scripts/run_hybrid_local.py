#!/usr/bin/env python3
"""本机一键 Docker 验收，使用本地模型，结果归档回工程 results/hybrid。"""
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
import uuid

PROJECT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',type=Path,default=Path('/state/partition/hdwang/models/Qwen3.5-35B-A3B-FP8'))
    p.add_argument('--source-dir',type=Path,default=PROJECT.parent/'sglang-hicache-qwen35')
    p.add_argument('--image',default='lmsysorg/sglang:dev')
    p.add_argument('--gpu',default='0')
    p.add_argument('--run-id',default=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-')+uuid.uuid4().hex[:6])
    args,extra=p.parse_known_args()
    if extra[:1]==['--']: extra=extra[1:]
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',args.run_id): p.error('运行名非法')
    if not args.gpu.isdigit(): p.error('GPU 必须为单张物理卡编号')
    if any(x.split('=')[0] not in ('--prefix-lengths','--suffix-lengths','--repeats','--no-plot','--timeout')
           for x in extra if x.startswith('--')): p.error('只允许覆盖 Driver 采样参数')
    gpu_csv=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv'],text=True)
    selected=[r for r in csv.DictReader(gpu_csv.splitlines(),skipinitialspace=True) if r['index']==args.gpu]
    if len(selected)!=1 or float(selected[0]['memory.used [MiB]'].split()[0])>512 or float(selected[0]['utilization.gpu [%]'].split()[0])>0:
        raise RuntimeError('选定 GPU 不空闲或不可见')
    image=json.loads(subprocess.check_output(['docker','image','inspect',args.image],text=True))[0]
    task=Path('/tmp/hicache-hybrid')/args.run_id
    task.mkdir(parents=True,exist_ok=False)
    archive=PROJECT/'results/hybrid'/args.run_id
    if archive.exists(): raise FileExistsError(archive)
    shutil.copytree(PROJECT,task/'project',ignore=shutil.ignore_patterns('.git','results','.cache','__pycache__'))
    shutil.copytree(args.source_dir/'python',task/'source/python',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (task/'data/home').mkdir(parents=True)
    command=['docker','run','--rm','--pull','never','--name','hicache-hybrid-'+args.run_id,
             '--cidfile',str(task/'container.id'),'--gpus','device='+args.gpu,'--ipc=host',
             '--user',f'{os.getuid()}:{os.getgid()}',
             '--mount',f'type=bind,src={task}/project,dst=/experiment,readonly',
             '--mount',f'type=bind,src={task}/source,dst=/source,readonly',
             '--mount',f'type=bind,src={args.model_dir.resolve()},dst=/model,readonly',
             '--mount',f'type=bind,src={task}/data,dst=/data',
             '--env','HOME=/data/home','--env','PYTHONUNBUFFERED=1','--env','MPLCONFIGDIR=/data/home/matplotlib',
             '--workdir','/experiment','--entrypoint','python3',image['Id'],'run_hybrid_job.py',
             '--model-dir','/model','--source-dir','/source','--output-dir','/data/run',*extra]
    provenance=dict(image_id=image['Id'],command=command,gpu=selected,source_dir=str(args.source_dir),
                    source_commit=subprocess.check_output(['git','-C',str(args.source_dir),'rev-parse','HEAD'],text=True).strip())
    (task/'outer.json').write_text(json.dumps(provenance,indent=2))
    (task/'source.patch').write_bytes(subprocess.check_output(['git','-C',str(args.source_dir),'diff','HEAD']))
    status=1
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        status=subprocess.call(command)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        cidpath=task/'container.id'
        if cidpath.exists():
            cid=cidpath.read_text().strip()
            if re.fullmatch('[a-f0-9]{64}',cid):
                subprocess.run(['docker','stop','--time','15',cid],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=30)
        archive.parent.mkdir(parents=True,exist_ok=True)
        if (task/'data/run').exists(): shutil.copytree(task/'data/run',archive)
        else: archive.mkdir()
        for name in ('outer.json','source.patch'): shutil.copyfile(task/name,archive/name)
        shutil.copytree(task/'project',archive/'code')
        signal.signal(signal.SIGTERM, previous)
    print('结果：'+str(archive),flush=True)
    return status


if __name__=='__main__': raise SystemExit(main())
