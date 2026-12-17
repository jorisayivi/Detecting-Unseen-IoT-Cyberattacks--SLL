"""Collect saved notebook outputs through temporary links, without copying predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))


def find_fits(inputs):
    fits={};duplicates=[];fingerprints={}
    for root in inputs:
        for path in sorted(Path(root).rglob('metrics.json')):
            directory=path.parent
            if not (directory/'_SUCCESS').exists() or not (directory/'identity.json').exists():
                continue
            metrics=json.loads(path.read_text());identity=json.loads((directory/'identity.json').read_text())
            pipeline=metrics.get('pipeline',{})
            if pipeline.get('study') not in {'main','mask_rate','group_semantics'}:
                continue
            # Synthetic orchestration tests must never be merged into real study results.
            session_files=[p/'session_identity.json' for p in directory.parents if (p/'session_identity.json').exists()]
            if any(json.loads(p.read_text()).get('test_only',False) for p in session_files):
                continue
            key=(pipeline['id'],metrics['label_fraction'])
            holdout=pipeline['holdout']
            fingerprint=identity['cache_fingerprint']
            if holdout in fingerprints and fingerprints[holdout]!=fingerprint:
                raise ValueError('Different cache populations detected for one holdout; do not combine them')
            fingerprints[holdout]=fingerprint
            if key in fits:
                previous=fits[key]
                if hashlib.sha256(previous.read_bytes()).digest()!=hashlib.sha256(path.read_bytes()).digest():
                    raise ValueError(f'Different results for {key}; attach only the selected final continuation output')
                duplicates.append(str(path));continue
            fits[key]=path
    return fits,duplicates


def main(args):
    from collect_results import collect
    fits,duplicates=find_fits(args.input)
    if not fits:
        raise ValueError('No completed real study fits found in attached notebook outputs')
    if args.scratch.exists() and any(args.scratch.iterdir()):
        raise ValueError('Merge scratch must be empty; use a fresh temporary directory')
    args.scratch.mkdir(parents=True,exist_ok=True)
    for (pipeline,budget),path in fits.items():
        target=args.scratch/pipeline
        if budget is not None:
            target.mkdir(exist_ok=True)
            target/=f'b{round(budget*100):03}'
        target.symlink_to(path.parent.resolve(),target_is_directory=True)
    args.output.mkdir(parents=True,exist_ok=True)
    summary=collect(args.scratch,args.output)
    (args.output/'merge_sources.json').write_text(json.dumps(dict(
        inputs=[str(p) for p in args.input],fits=[str(p) for p in fits.values()],
        identical_duplicate_results_ignored=duplicates),indent=2))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,nargs='+',default=[Path('/kaggle/input')])
    parser.add_argument('--scratch',type=Path,default=Path('/kaggle/temp/merged-iot-runs'))
    parser.add_argument('--output',type=Path,default=Path('/kaggle/working/final_results'))
    main(parser.parse_args())
