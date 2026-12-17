"""Run one bounded Kaggle experiment chunk with one process per visible GPU."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from cache_holdout import cache_holdout
from make_overnight_plan import build


def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2),encoding='utf-8')


def output_bytes(root):
    total=0
    for path in Path(root).rglob('*'):
        try:
            if path.is_file():total+=path.stat().st_size
        except FileNotFoundError:
            # A checkpoint may be atomically renamed by an active worker.
            continue
    return total


def choose_jobs(holdout,seed,study):
    plan=build()
    kind='cpu' if study=='baseline' else 'gpu'
    jobs=[]
    for index,pipeline in enumerate(plan[kind]):
        if pipeline['holdout']!=holdout or pipeline['seed']!=seed:
            continue
        if study=='main' and pipeline['study']!='main':
            continue
        if study=='ablations' and pipeline['study']=='main':
            continue
        jobs.append(dict(kind=kind,index=index,pipeline=pipeline))
    if not jobs:
        raise ValueError('No matching jobs; ablations are defined only for Recon')
    return jobs


def fit_directories(runs,job):
    base=Path(runs)/job['pipeline']['id']
    if job['kind']=='cpu':
        return [base]
    return [base/f'b{round(f*100):03}' for f in job['pipeline']['label_fractions']]


def complete(runs,job):
    return all((path/'_SUCCESS').exists() for path in fit_directories(runs,job))


def restore(resume,runs,jobs):
    if resume is None:
        return
    resume,runs=Path(resume).resolve(),Path(runs).resolve()
    if not resume.is_dir() or resume==runs or runs.is_relative_to(resume):
        raise ValueError('Resume input must be a separate saved runs directory')
    for job in jobs:
        source=resume/job['pipeline']['id']
        target=runs/job['pipeline']['id']
        if source.exists():
            if target.exists():
                raise ValueError('Resume target already exists; use a fresh output directory')
            shutil.copytree(source,target)


def validate_existing(runs,jobs,cache,args):
    from train import defaults,code_hash
    expected=defaults()
    expected.update(pretrain_epochs=args.pretrain_epochs,finetune_epochs=args.finetune_epochs,batch_size=args.batch_size)
    fingerprint=json.loads((cache/'metadata.json').read_text())['cache_fingerprint']
    for job in jobs:
        for path in (Path(runs)/job['pipeline']['id']).rglob('identity.json'):
            identity=json.loads(path.read_text())
            if (identity['pipeline']!=job['pipeline'] or identity['config']!=expected
                or identity['cache_fingerprint']!=fingerprint or identity['code_sha256']!=code_hash()):
                raise ValueError(f'Restored checkpoint configuration/code/cache mismatch: {path}')


def command(job,cache_root,runs,args):
    cmd=[sys.executable,str(ROOT/'scripts/train.py'),'--kind',job['kind'],'--index',str(job['index']),
        '--cache-root',str(cache_root),'--output',str(runs),'--pretrain-epochs',str(args.pretrain_epochs),
        '--finetune-epochs',str(args.finetune_epochs),'--batch-size',str(args.batch_size)]
    if args.cpu_test:
        cmd += ['--device','cpu']
    return cmd


def run_queue(jobs,runs,logdir,cache_root,args,devices,deadline):
    pending=[job for job in jobs if not complete(runs,job)]
    active, exits = {}, []
    try:
        while pending or active:
            used=output_bytes(args.output)
            if time.monotonic()>=deadline or used>17_500_000_000:
                print('Session time/output budget reached; stopping before Kaggle session expiry.',flush=True)
                break
            for slot,device in enumerate(devices):
                if slot in active or not pending:
                    continue
                job=pending.pop(0)
                logfile=logdir/(job['pipeline']['id']+'.log')
                handle=logfile.open('a',encoding='utf-8')
                env=os.environ.copy()
                # train.py also uses this existing variable for its CPU thread budget.
                env.update(SLURM_CPUS_PER_TASK=str(args.threads_per_worker),
                           OMP_NUM_THREADS=str(args.threads_per_worker),
                           OPENBLAS_NUM_THREADS=str(args.threads_per_worker),PYTHONUNBUFFERED='1',
                           MPLBACKEND='Agg')
                if device is not None:
                    env['CUDA_VISIBLE_DEVICES']=device
                process=subprocess.Popen(command(job,cache_root,runs,args),stdout=handle,stderr=subprocess.STDOUT,env=env)
                active[slot]=dict(process=process,handle=handle,job=job,logfile=logfile,offset=0)
                print(f"Started {job['pipeline']['id']} on device {device or 'CPU'}",flush=True)
            for slot,item in list(active.items()):
                with item['logfile'].open(encoding='utf-8',errors='replace') as handle:
                    handle.seek(item['offset']);text=handle.read();item['offset']=handle.tell()
                for line in text.splitlines()[-2:]:
                    print(f"[{item['job']['pipeline']['id']}] {line}",flush=True)
                status=item['process'].poll()
                if status is not None:
                    item['handle'].close()
                    exits.append(dict(pipeline=item['job']['pipeline']['id'],exit_code=status,
                                      complete=complete(runs,item['job'])))
                    print(json.dumps(exits[-1]),flush=True)
                    del active[slot]
            dump(args.output/'progress.json',dict(finished=exits,pending=[j['pipeline']['id'] for j in pending],
                running=[i['job']['pipeline']['id'] for i in active.values()]))
            if pending or active:
                time.sleep(3)
    finally:
        for item in active.values():
            item['process'].terminate()
        for item in active.values():
            try: item['process'].wait(timeout=15)
            except subprocess.TimeoutExpired: item['process'].kill();item['process'].wait()
            item['handle'].close()
            exits.append(dict(pipeline=item['job']['pipeline']['id'],exit_code=item['process'].returncode,
                              complete=complete(runs,item['job']),stopped_for_budget=True))
    return exits


def main(args):
    started=time.monotonic()
    args.prepared,args.output,args.scratch=args.prepared.resolve(),args.output.resolve(),args.scratch.resolve()
    if args.output==args.scratch or args.output.is_relative_to(args.scratch) or args.scratch.is_relative_to(args.output):
        raise ValueError('Saved outputs and temporary caches must be separate directory trees')
    jobs=choose_jobs(args.holdout,args.seed,args.study)
    meta=json.loads((args.prepared/'metadata.json').read_text())
    if not (args.prepared/'_SUCCESS').exists() or (meta['subset_for_testing_only'] and not args.cpu_test):
        raise ValueError('Attach the complete prepared study dataset, not a testing fixture')
    import torch
    if args.study=='baseline' or args.cpu_test:
        devices=[None]
    else:
        if not torch.cuda.is_available():
            raise RuntimeError('Select GPU T4 x2 and start a GPU session before training')
        visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
        tokens=visible.split(',') if visible and visible!='-1' else [str(i) for i in range(torch.cuda.device_count())]
        devices=tokens[:min(args.workers,torch.cuda.device_count())]
        if not devices:
            raise RuntimeError('No visible CUDA device')
    args.output.mkdir(parents=True,exist_ok=True);args.scratch.mkdir(parents=True,exist_ok=True)
    identity=dict(holdout=args.holdout,seed=args.seed,study=args.study,max_train=args.max_train,
        eval_cap=args.eval_cap,pretrain_epochs=args.pretrain_epochs,finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,prepared=str(args.prepared),threads_per_worker=args.threads_per_worker,
        test_only=bool(args.cpu_test))
    identity_path=args.output/'session_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text())!=identity:
        raise ValueError('Session configuration changed; use a fresh output directory')
    dump(identity_path,identity)
    logdir=args.output/'logs';logdir.mkdir(exist_ok=True)
    runs=args.output/'runs';runs.mkdir(exist_ok=True)
    restore(args.resume_runs,runs,jobs)
    cache_root=args.scratch/'cache';cache=cache_root/args.holdout
    if not (cache/'_SUCCESS').exists():
        cache_holdout(args.prepared,cache,args.holdout,args.max_train,args.eval_cap)
    cached=json.loads((cache/'metadata.json').read_text())
    if (cached['max_train_records']!=args.max_train or cached['max_eval_per_family']!=args.eval_cap
        or Path(cached['prepared_metadata']).resolve()!=args.prepared/'metadata.json'):
        raise ValueError('Temporary cache belongs to another configuration; use a fresh scratch directory')
    validate_existing(runs,jobs,cache,args)
    lineage=args.output/'cache_provenance'/args.holdout;lineage.mkdir(parents=True,exist_ok=True)
    for source in cache.iterdir():
        if source.suffix=='.json' or source.name.endswith('.indices.npy'):
            shutil.copyfile(source,lineage/source.name)
    with (args.output/'packages.txt').open('w') as handle:
        subprocess.run([sys.executable,'-m','pip','freeze'],stdout=handle,check=True)
    hardware=dict(torch=torch.__version__,cuda_build=torch.version.cuda,
        gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        cpu_workers=len(devices),threads_per_worker=args.threads_per_worker)
    dump(args.output/'hardware.json',hardware)
    deadline=started+args.hours*3600
    # Reuse the existing small pilot; it is excluded from all study summaries.
    if args.study!='baseline' and not args.cpu_test:
        pilot_cache=cache_root/'pilot_Recon'
        if not (pilot_cache/'_SUCCESS').exists():
            cache_holdout(args.prepared,pilot_cache,'Recon',50000,2000)
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=devices[0],SLURM_CPUS_PER_TASK=str(args.threads_per_worker),PYTHONUNBUFFERED='1')
        with (logdir/'pilot.log').open('a') as log:
            try:
                status=subprocess.run([sys.executable,str(ROOT/'scripts/train.py'),'--kind','pilot',
                    '--cache-root',str(cache_root),'--output',str(runs)],stdout=log,stderr=subprocess.STDOUT,env=env,
                    timeout=max(1,min(3600,deadline-time.monotonic()))).returncode
            except subprocess.TimeoutExpired:
                status=124
        if status:
            dump(args.output/'session_summary.json',dict(status='pilot_failed',exit_code=status,expected_fits=0,
                 message='Main training did not start. Inspect logs/pilot.log.'))
            print('PILOT FAILED. Outputs retained; inspect logs/pilot.log.',flush=True)
            return
    exits=run_queue(jobs,runs,logdir,cache_root,args,devices,deadline)
    expected=[p for j in jobs for p in fit_directories(runs,j)]
    completed=[str(p.relative_to(args.output)) for p in expected if (p/'_SUCCESS').exists()]
    summary=dict(status='complete' if len(completed)==len(expected) else 'partial',expected_fits=len(expected),
        completed_fits=len(completed),completed=completed,exits=exits,test_only=bool(args.cpu_test),
        missing=[str(p.relative_to(args.output)) for p in expected if not (p/'_SUCCESS').exists()],
        elapsed_seconds=time.monotonic()-started,
        note='This is one study chunk. The complete study has 105 fits. Completed stages can be resumed; interrupted stages restart.')
    dump(args.output/'session_summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/collect_results.py'),'--runs',str(runs),
                    '--output',str(args.output/'results')],check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--scratch',type=Path,required=True)
    parser.add_argument('--holdout',choices=['Recon','Web','Mirai'],default='Recon')
    parser.add_argument('--seed',type=int,choices=[17,29,43],default=17)
    parser.add_argument('--study',choices=['main','ablations','baseline'],default='main')
    parser.add_argument('--max-train',type=int,default=2000000)
    parser.add_argument('--eval-cap',type=int,default=0)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--threads-per-worker',type=int,default=2)
    parser.add_argument('--hours',type=float,default=9)
    parser.add_argument('--pretrain-epochs',type=int,default=30)
    parser.add_argument('--finetune-epochs',type=int,default=60)
    parser.add_argument('--batch-size',type=int,default=4096)
    parser.add_argument('--resume-runs',type=Path)
    parser.add_argument('--cpu-test',action='store_true',help='Smoke test only; no GPU pilot')
    args=parser.parse_args()
    if args.hours<=0 or args.workers<1 or args.threads_per_worker<1:
        parser.error('Time, workers and thread count must be positive')
    main(args)
