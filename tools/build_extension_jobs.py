"""Build full extension notebooks from a committed source pin, without pilots."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from build_kaggle_notebooks import source_bundle, bootstrap_cell

SOURCES = ['redaabid/iot-prepare-cli/1', 'redaabid/iot-main-recon-s17/1',
           'redaabid/iot-core-recon-completion/1', 'redaabid/iot-core-web-mirai/1']


def build(revision, output, username):
    if not re.fullmatch('[a-f0-9]{40}',revision) or not re.fullmatch('[A-Za-z0-9_-]+',username):
        raise ValueError('Supply a full source commit and valid Kaggle username')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    bundle = source_bundle(revision)
    bootstrap = bootstrap_cell(revision,bundle)
    entries = []
    for batch, fits in [('a',20),('b',16)]:
        slug = 'iot-extension-v1-'+batch
        driver = f'''# Full predeclared study. No pilot and no test-based scheduling.
run_script("extension_session.py", "--batch", "{batch}",
    "--output", "/kaggle/working/extension_{batch}",
    "--scratch", "/kaggle/temp/extension_{batch}", "--hours", 9.5)
'''
        cells = [dict(cell_type='markdown',metadata={},source=[
            f'# Contrastive learning and tabular attention: full batch {batch}\n',
            f'{fits} new fits, private pinned data/model inputs, no GPU pilot.\n',
            'Original results remain unchanged. Synthetic tests were run locally before submission.\n'])]
        for source in [bootstrap,driver]:
            ast.parse(source)
            cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=source.splitlines(True)))
        for index,cell in enumerate(cells):
            cell['id'] = hashlib.sha256((str(index)+''.join(cell['source'])).encode()).hexdigest()[:16]
        notebook = dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
            language_info=dict(name='python'),extension_source_revision=revision),nbformat=4,nbformat_minor=5)
        folder = output/slug; folder.mkdir(exist_ok=True)
        (folder/'job.ipynb').write_text(json.dumps(notebook,indent=2)+'\n',encoding='utf-8')
        metadata = dict(id=f'{username}/{slug}',title=slug,code_file='job.ipynb',language='python',
            kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
            machine_shape='NvidiaTeslaT4',kernel_sources=SOURCES,dataset_sources=[],competition_sources=[],model_sources=[])
        (folder/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
        entries.append(dict(reference=metadata['id'],folder=str(folder.resolve()),batch=batch,
            expected_new_fits=fits,expected_pretraining_checkpoints=fits//4,
            expected_reference_evaluations=fits//2,source_revision=revision,
            notebook_sha256=hashlib.sha256((folder/'job.ipynb').read_bytes()).hexdigest(),gpu_pilot=False))
    manifest = dict(jobs=entries,expected_new_fits=36,expected_new_pretrains=9,
                    expected_reference_evaluations=18,source_revision=revision,inputs=SOURCES,gpu_pilot=False)
    (output/'extension_jobs.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return manifest


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--revision',required=True);p.add_argument('--username',default='redaabid')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); print(json.dumps(build(a.revision,a.output,a.username),indent=2))
