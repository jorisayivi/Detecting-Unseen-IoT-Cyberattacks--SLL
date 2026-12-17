"""Prepare private Kaggle CLI job folders; this does not submit or run anything."""
import argparse
import ast
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]


def configure(notebook,values):
    for cell in notebook['cells']:
        if cell['cell_type']!='code':
            continue
        source=''.join(cell['source'])
        for key,value in values.items():
            source=re.sub(r'^'+re.escape(key)+r' = .*$',key+' = '+repr(value),source,flags=re.MULTILINE)
        ast.parse(source)
        cell.update(source=source.splitlines(True),outputs=[],execution_count=None)
    return notebook


def build(output,username,prepared_source):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',username):
        raise ValueError('Supply a Kaggle username, not a URL')
    if not re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_-]+(?:/[0-9]+)?',prepared_source):
        raise ValueError('Prepared source must be owner/notebook-slug, optionally /version')
    output=Path(output)
    entries=[]
    def write(slug,template,values,gpu=False,sources=None):
        folder=output/slug;folder.mkdir(parents=True,exist_ok=True)
        notebook=configure(json.loads((ROOT/'notebooks'/template).read_text()),values)
        (folder/'job.ipynb').write_text(json.dumps(notebook,indent=2)+'\n',encoding='utf-8')
        metadata=dict(id=f'{username}/{slug}',title=slug,code_file='job.ipynb',
            language='python',kernel_type='notebook',is_private=True,
            enable_gpu=gpu,enable_internet=True,dataset_sources=[],competition_sources=[],
            kernel_sources=sources or [],model_sources=[])
        if gpu:metadata['machine_shape']='NvidiaTeslaT4'
        (folder/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
        entries.append(dict(id=metadata['id'],folder=str(folder.resolve()),gpu=gpu))
    write('iot-prepare-cli','01_prepare_data.ipynb',{})
    training_sources=[]
    for holdout in ['Recon','Web','Mirai']:
        for seed in [17,29,43]:
            slug=f'iot-main-{holdout.lower()}-s{seed}'
            write(slug,'02_train_gpu.ipynb',dict(HOLDOUT=holdout,SEED=seed,STUDY='main'),
                  gpu=True,sources=[prepared_source])
            training_sources.append(f'{username}/{slug}')
        slug=f'iot-baseline-{holdout.lower()}'
        write(slug,'03_isolation_forest_cpu.ipynb',dict(HOLDOUT=holdout),sources=[prepared_source])
        training_sources.append(f'{username}/{slug}')
    for seed in [17,29,43]:
        slug=f'iot-ablations-recon-s{seed}'
        write(slug,'02_train_gpu.ipynb',dict(HOLDOUT='Recon',SEED=seed,STUDY='ablations'),
              gpu=True,sources=[prepared_source])
        training_sources.append(f'{username}/{slug}')
    write('iot-final-results','04_collect_results.ipynb',{},sources=training_sources)
    (output/'jobs.json').write_text(json.dumps(dict(prepared_source=prepared_source,jobs=entries),indent=2)+'\n')
    print(f'Prepared {len(entries)} private jobs in {output.resolve()}; no jobs submitted.')
    return entries


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/kaggle_jobs')
    parser.add_argument('--username',required=True)
    parser.add_argument('--prepared-source',required=True)
    args=parser.parse_args()
    build(args.output,args.username,args.prepared_source)
