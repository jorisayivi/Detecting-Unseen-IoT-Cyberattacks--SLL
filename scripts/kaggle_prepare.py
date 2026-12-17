"""CPU-only Kaggle preparation: temporary raw/ingest files, saved clean arrays."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def source_revision(root=ROOT):
    """Read the pinned revision from a notebook bundle or a normal Git checkout."""
    marker = Path(root)/'SOURCE_REVISION'
    if marker.exists():
        revision = marker.read_text().strip()
    else:
        revision = subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('Invalid source revision')
    return revision


def size_bytes(directory):
    return sum(p.stat().st_size for p in Path(directory).rglob('*') if p.is_file())


def publish(prepared, output, code_revision):
    """Publish only complete preparation; final path appears after a completed move."""
    prepared, output = Path(prepared), Path(output)
    if not (prepared/'_SUCCESS').exists():
        raise ValueError('Cannot publish incomplete preparation')
    metadata = json.loads((prepared/'metadata.json').read_text())
    if metadata['subset_for_testing_only']:
        raise ValueError('A testing subset cannot be published as the Kaggle study dataset')
    if output.exists():
        raise ValueError('Output already exists; preserve it and use a new output path')
    manifest = dict(kind='unseen_iot_prepared', code_revision=code_revision,
        source_revision=metadata['source_revision'], source_records=metadata['source_records'],
        retained_unique_records=metadata['retained_unique_records'],
        prepared_metadata_sha256=hashlib.sha256((prepared/'metadata.json').read_bytes()).hexdigest(),
        features=len(metadata['features']), model_statistics_fitted=False)
    (prepared/'platform_manifest.json').write_text(json.dumps(manifest,indent=2))
    required = size_bytes(prepared)
    if required > 18_500_000_000:
        raise ValueError('Prepared output exceeds the safe saved-output budget; review metadata before continuing')
    output.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(output.parent).free < required + 500_000_000:
        raise OSError('Insufficient free space to publish the prepared output')
    staging = output.with_name('.'+output.name+'-publishing')
    if staging.exists():
        raise ValueError('An earlier publication is incomplete; use a fresh output path')
    shutil.move(str(prepared),str(staging))
    staging.rename(output)
    return manifest


def main(args):
    scratch, output = args.scratch.resolve(), args.output.resolve()
    scratch.mkdir(parents=True,exist_ok=True)
    if output.is_relative_to(scratch) or scratch.is_relative_to(output):
        raise ValueError('Saved output and temporary scratch must be separate directory trees')
    if (output/'_SUCCESS').exists():
        print('Complete prepared output already exists; no repeated download or preparation.',flush=True)
        return
    if shutil.disk_usage(scratch).free < 43_000_000_000:
        raise OSError('Full preparation needs about 43 GB free temporary space; paste the disk diagnostic before continuing')
    raw, prepared = scratch/'raw', scratch/'prepared_build'
    def run(script,*options):
        subprocess.run([sys.executable,str(ROOT/'scripts'/script),*map(str,options)],check=True)
    run('download_data.py','--output',raw,'--workers',4)
    run('audit_csv.py','--data',raw,'--output',scratch/'schema_audit.json')
    audit=json.loads((scratch/'schema_audit.json').read_text())
    if audit['errors'] or audit['files_audited'] != 309:
        raise ValueError('Schema audit failed or corpus is incomplete')
    if not (prepared/'_SUCCESS').exists():
        run('prepare_data.py','--data',raw,'--output',prepared)
    shutil.copyfile(scratch/'schema_audit.json',prepared/'schema_audit.json')
    shutil.copyfile(raw/'download_receipt.json',prepared/'download_receipt.json')
    revision=source_revision()
    manifest=publish(prepared,output,revision)
    print(json.dumps(manifest,indent=2),flush=True)
    print('Preparation complete. Save this notebook version and attach its output to the GPU notebook.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scratch',type=Path,default=Path('/kaggle/temp/unseen-iot-preparation'))
    parser.add_argument('--output',type=Path,default=Path('/kaggle/working/prepared_v1'))
    main(parser.parse_args())
