"""Package the 93 remaining fits using the first job's exact embedded source.

This builder performs no authentication or submission. Supply the notebook pulled
from the verified Recon/17 job. Three independent saved jobs cover the remaining
matrix, so scheduling later chunks does not depend on a local laptop controller.
"""
import argparse
import ast
import base64
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

SOURCE_PIN = 'cb37cb5eb35d7e55b2773637eebeeb7be37d1387'
SOURCE_BUNDLE_SHA256 = '834598dff94b600dfd63d4ad6bbb672388c4a557c976afcdbd383056d3ffee62'
PREPARED_SOURCE = 'redaabid/iot-prepare-cli/1'


def remaining_batches():
    recon = [('Recon', seed, 'main') for seed in (29, 43)]
    recon += [('Recon', seed, 'ablations') for seed in (17, 29, 43)]
    other = [(family, seed, 'main') for family in ('Web', 'Mirai') for seed in (17, 29, 43)]
    baseline = [(family, seed, 'baseline') for family in ('Web', 'Mirai') for seed in (17, 29, 43)]
    return [dict(slug='iot-core-recon-completion', gpu=True, chunks=recon),
            dict(slug='iot-core-web-mirai', gpu=True, chunks=other),
            dict(slug='iot-baselines-web-mirai', gpu=False, chunks=baseline)]


def expected_fits(plan, chunks):
    result = []
    for family, seed, study in chunks:
        kind = 'cpu' if study == 'baseline' else 'gpu'
        for pipeline in plan[kind]:
            if pipeline['holdout'] != family or pipeline['seed'] != seed:
                continue
            if kind == 'gpu' and (pipeline['study'] == 'main') != (study == 'main'):
                continue
            for budget in pipeline.get('label_fractions', [None]):
                result.append((pipeline['id'], budget))
    if len(result) != len(set(result)):
        raise ValueError('Duplicate fits in batch')
    return result


def verify_matrix(plan, batches):
    all_fits = {(p['id'], budget) for kind in ('gpu', 'cpu') for p in plan[kind]
                for budget in p.get('label_fractions', [None])}
    completed = set(expected_fits(plan, [('Recon', 17, 'main')]))
    completed.update(expected_fits(plan, [('Recon', seed, 'baseline') for seed in (17, 29, 43)]))
    scheduled = [fit for batch in batches for fit in expected_fits(plan, batch['chunks'])]
    if (len(all_fits) != 105 or len(completed) != 12 or len(scheduled) != 93
            or len(set(scheduled)) != 93 or set(scheduled) != all_fits - completed):
        raise ValueError('Completion batches do not exactly cover the 93 missing fits')
    return completed


def read_original(notebook):
    value = json.loads(Path(notebook).read_text(encoding='utf-8'))
    code = [''.join(c['source']) for c in value['cells'] if c['cell_type'] == 'code']
    bootstrap = next(s for s in code if 'BUNDLE_SHA256 =' in s)
    pin = re.search(r'CODE_REVISION = [\'"]([a-f0-9]{40})[\'"]', bootstrap).group(1)
    data = base64.b64decode(re.search(r'base64.b64decode\("([^"]+)"\)', bootstrap).group(1))
    if pin != SOURCE_PIN or hashlib.sha256(data).hexdigest() != SOURCE_BUNDLE_SHA256:
        raise ValueError('Use the exact notebook pulled from the verified first job')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        plan = json.loads(archive.read('configs/overnight_plan.json'))
    attach = next(s for s in code if 'candidates = []' in s and 'platform_manifest.json' in s)
    diagnostics = next(s for s in code if 'get_device_properties' in s)
    tests = next(s for s in code if '"unittest"' in s)
    return value, plan, [diagnostics, bootstrap, attach, tests]


def driver_source(batch, plan):
    expected = expected_fits(plan, batch['chunks'])
    # This only schedules the original, unmodified kaggle_session.py. Numerical
    # configuration, model selection, cache construction and scoring stay frozen.
    return '''import time
from datetime import datetime, timezone

CHUNKS = ''' + repr(batch['chunks']) + '''
EXPECTED_FITS = ''' + str(len(expected)) + '''
BATCH_NAME = ''' + repr(batch['slug']) + '''
SOURCE_PIN = ''' + repr(SOURCE_PIN) + '''
EXPECTED_PREPARED_SHA256 = "1bc926d25898dc75205369dda202ef0724da49a08eca5194a45b6568752a63a3"
assert hashlib.sha256((PREPARED / "metadata.json").read_bytes()).hexdigest() == EXPECTED_PREPARED_SHA256
BATCH_HOURS = 9
STARTED = time.monotonic()
DEADLINE = STARTED + BATCH_HOURS * 3600
records = []
receipt = Path("/kaggle/working/batch_summary.json")

def save_batch(status):
    completed = sum(r.get("completed_fits", 0) for r in records)
    value = dict(batch=BATCH_NAME, source_pin=SOURCE_PIN, status=status,
        expected_fits=EXPECTED_FITS, completed_fits=completed,
        elapsed_seconds=time.monotonic()-STARTED, chunks=records,
        updated_utc=datetime.now(timezone.utc).isoformat(),
        note="Uses original full-data training configuration; pilots excluded. Completed stages are saved even if later chunks fail.")
    receipt.write_text(json.dumps(value, indent=2))
    print(json.dumps({k:v for k,v in value.items() if k != "chunks"}), flush=True)

save_batch("running")
for holdout, seed, study in CHUNKS:
    remaining = DEADLINE - time.monotonic() - 600
    used = sum(p.stat().st_size for p in Path("/kaggle/working").rglob("*") if p.is_file())
    if remaining < 120 or used > 15_000_000_000:
        print("Batch time/output guard reached; retaining completed chunks.", flush=True)
        break
    out = Path(f"/kaggle/working/{study}_{holdout}_s{seed}")
    record = dict(holdout=holdout, seed=seed, study=study, output=str(out))
    arguments = ["--prepared", PREPARED, "--output", out,
        "--scratch", f"/kaggle/temp/iot-batch-{holdout}", "--holdout", holdout,
        "--seed", seed, "--study", study, "--max-train", 2_000_000,
        "--eval-cap", 0, "--workers", 2, "--threads-per-worker", 4 if study == "baseline" else 2,
        "--hours", remaining/3600, "--pretrain-epochs", 30,
        "--finetune-epochs", 60, "--batch-size", 4096]
    print(f"START CHUNK {holdout} / {seed} / {study}", flush=True)
    try:
        run_script("kaggle_session.py", *arguments)
        record.update(json.loads((out / "session_summary.json").read_text()))
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__)
        if (out / "session_summary.json").exists():
            record.update(json.loads((out / "session_summary.json").read_text()))
    records.append(record)
    save_batch("running")

complete = (len(records) == len(CHUNKS) and all(r.get("status") == "complete" for r in records)
            and sum(r.get("completed_fits", 0) for r in records) == EXPECTED_FITS)
save_batch("complete" if complete else "partial")
if any(r.get("completed_fits", 0) for r in records):
    run_script("merge_kaggle_results.py", "--input", "/kaggle/working",
        "--scratch", "/kaggle/temp/batch-merged", "--output", "/kaggle/working/batch_results")
if not complete:
    raise RuntimeError("Batch incomplete: inspect batch_summary.json and chunk logs; do not treat it as a full study.")
'''


def cell(kind, source):
    value = dict(cell_type=kind, metadata={}, source=source.splitlines(True),
                 id=hashlib.sha256((kind+'\n'+source).encode()).hexdigest()[:16])
    if kind == 'code':
        value.update(outputs=[], execution_count=None)
    return value


def build(original, output, username):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', username):
        raise ValueError('Supply a Kaggle username')
    template, plan, code = read_original(original)
    batches = remaining_batches()
    verify_matrix(plan, batches)
    output = Path(output)
    entries = []
    for batch in batches:
        folder = output / batch['slug']
        folder.mkdir(parents=True, exist_ok=True)
        notebook = copy.deepcopy(template)
        description = (f"# Complete the frozen core study: {batch['slug']}\n\n"
            f"Expected evaluated fits: {len(expected_fits(plan, batch['chunks']))}. "
            f"Original source `{SOURCE_PIN}`, unchanged training settings and prepared input version 1. "
            "All chunks are scheduled inside this saved job; no local controller is needed. "
            "The final study also requires the first two completed jobs and the other completion batches.\n")
        sources = [code[0], code[1], code[2]]
        if batch['gpu']:
            sources.append(code[3])
        sources.append(driver_source(batch, plan))
        for source in sources:
            ast.parse(source)
        notebook['cells'] = [cell('markdown', description)] + [cell('code', s) for s in sources]
        notebook['metadata']['completion_batch'] = dict(source_pin=SOURCE_PIN,
            expected_fits=len(expected_fits(plan, batch['chunks'])),
            builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (folder/'job.ipynb').write_text(json.dumps(notebook, indent=2)+'\n', encoding='utf-8')
        metadata = dict(id=f'{username}/{batch["slug"]}', title=batch['slug'], code_file='job.ipynb',
            language='python', kernel_type='notebook', is_private=True,
            enable_gpu=batch['gpu'], enable_internet=True, enable_tpu=False,
            dataset_sources=[], competition_sources=[], kernel_sources=[PREPARED_SOURCE], model_sources=[])
        if batch['gpu']:
            metadata['machine_shape'] = 'NvidiaTeslaT4'
        (folder/'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
        entries.append(dict(reference=metadata['id'], folder=str(folder.resolve()), gpu=batch['gpu'],
            expected_fits=len(expected_fits(plan, batch['chunks'])), chunks=batch['chunks'],
            fits=expected_fits(plan, batch['chunks']), source_pin=SOURCE_PIN))
    output.mkdir(parents=True, exist_ok=True)
    (output/'completion_jobs.json').write_text(json.dumps(dict(prepared=PREPARED_SOURCE,
        completed_before=12, expected_new_fits=93, jobs=entries), indent=2)+'\n', encoding='utf-8')
    return entries


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-notebook', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--username', required=True)
    args = parser.parse_args()
    for entry in build(args.original_notebook, args.output, args.username):
        print(f"Prepared {entry['reference']}: {entry['expected_fits']} fits; not submitted")
