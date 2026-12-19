"""Execute a full saved batch, two independent workers per T4 x2 notebook."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extension_inputs import find_prepared, original_run, original_lineage, materialize, read, sha256

BATCHES = {
    'a': [('Recon',17), ('Web',17), ('Mirai',17), ('Recon',29), ('Mirai',43)],
    'b': [('Recon',43), ('Web',29), ('Mirai',29), ('Web',43)],
}


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temporary, path)


def session(inputs, output, scratch, batch, hours=9.5):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Full extension requires GPU; no CPU fallback or pilot')
    output, scratch, inputs = map(lambda p: Path(p).resolve(), (output, scratch, inputs))
    if output == scratch or output.is_relative_to(scratch) or scratch.is_relative_to(output):
        raise ValueError('Saved outputs and temporary caches must be separate')
    output.mkdir(parents=True, exist_ok=True); scratch.mkdir(parents=True, exist_ok=True)
    cases = BATCHES[batch]
    prepared = find_prepared(inputs)
    config = ROOT/'configs/extension_v1.json'
    identity = dict(batch=batch, cases=cases, config=read(config), source_revision=(ROOT/'SOURCE_REVISION').read_text().strip(),
                    prepared_metadata_sha256=sha256(prepared/'metadata.json'))
    identity_path = output/'session_identity.json'
    if identity_path.exists() and read(identity_path) != json.loads(json.dumps(identity)):
        raise ValueError('Session changed; select a new output namespace')
    atomic_json(identity_path, identity)
    atomic_json(output/'hardware.json', dict(torch=torch.__version__, cuda_build=torch.version.cuda,
                gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                gpu_pilot=False, threads_per_worker=2))
    with (output/'packages.txt').open('w') as packages:
        subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=packages, check=True)
    began = time.monotonic(); deadline = began + hours*3600
    for family in sorted(set(f for f,_ in cases)):
        lineage = original_lineage(original_run(inputs, family, 17), family)
        materialize(prepared, lineage, scratch/'cache'/family)
        saved = output/'cache_provenance'/family
        if not saved.exists(): shutil.copytree(lineage, saved)
    pending = list(cases); active = {}; finished = []
    logdir = output/'logs'; logdir.mkdir(exist_ok=True)
    def save(status):
        atomic_json(output/'batch_summary.json', dict(status=status, batch=batch,
            expected_new_fits=len(cases)*4, expected_pretrains=len(cases), expected_references=len(cases)*2,
            finished=finished, pending=pending, active=[v['case'] for v in active.values()],
            seconds=time.monotonic()-began, updated_utc=datetime.now(timezone.utc).isoformat(),
            source_revision=identity['source_revision'], gpu_pilot=False))
    try:
        while pending or active:
            if time.monotonic() >= deadline:
                raise TimeoutError('Saved session time guard reached; completed stages retained')
            for slot in range(min(2, torch.cuda.device_count())):
                if slot in active or not pending: continue
                family, seed = pending.pop(0)
                directory = output/'cases'/f'{family}_s{seed}'
                logfile = logdir/f'{family}_s{seed}.log'
                handle = logfile.open('a', encoding='utf-8')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES=str(slot), IOTIDS_NUM_THREADS='2', OMP_NUM_THREADS='2',
                           OPENBLAS_NUM_THREADS='2', PYTHONUNBUFFERED='1', MPLBACKEND='Agg')
                command = [sys.executable, str(ROOT/'scripts/train_extension.py'), '--cache', str(scratch/'cache'/family),
                    '--inputs', str(inputs), '--output', str(directory), '--config', str(config),
                    '--holdout', family, '--seed', str(seed)]
                process = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
                active[slot] = dict(process=process, handle=handle, case=[family,seed], logfile=logfile, offset=0)
                print(f'Started full extension {family}/{seed} on GPU {slot}; four fits, no pilot', flush=True)
            for slot, item in list(active.items()):
                with item['logfile'].open(encoding='utf-8', errors='replace') as log:
                    log.seek(item['offset']); new = log.read(); item['offset'] = log.tell()
                for line in new.splitlines()[-2:]: print(f'[{item["case"]}] {line}', flush=True)
                status = item['process'].poll()
                if status is not None:
                    item['handle'].close()
                    family, seed = item['case']
                    complete = (output/'cases'/f'{family}_s{seed}'/'_SUCCESS').exists()
                    finished.append(dict(case=item['case'], exit_code=status, complete=complete))
                    del active[slot]
            save('running')
            if pending or active: time.sleep(3)
    except BaseException:
        save('interrupted')
        raise
    finally:
        for item in active.values(): item['process'].terminate()
        for item in active.values():
            try: item['process'].wait(timeout=15)
            except subprocess.TimeoutExpired: item['process'].kill(); item['process'].wait()
            item['handle'].close()
    complete = len(finished) == len(cases) and all(v['complete'] and v['exit_code']==0 for v in finished)
    save('complete' if complete else 'partial')
    if not complete: raise RuntimeError('Full batch incomplete; inspect per-case logs and success markers')
    subprocess.run([sys.executable, str(ROOT/'scripts/collect_extension.py'), '--input', str(output),
                    '--output', str(output/'results'), '--expected-cases', str(len(cases))], check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, default=Path('/kaggle/input'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scratch', type=Path, required=True)
    p.add_argument('--batch', choices=['a','b'], required=True)
    p.add_argument('--hours', type=float, default=9.5)
    a = p.parse_args()
    session(a.inputs, a.output, a.scratch, a.batch, a.hours)
