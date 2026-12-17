"""Generate the self-contained Kaggle notebook for the optional alert-discovery run.

The notebook reads two completed outputs (the prepared corpus and one frozen core
chunk), rebuilds that chunk's temporary holdout cache, exports the discovery
alerts of one predeclared fit, groups them and compares clustering methods. It
never trains or changes the core study.

The embedded source is the working tree's `iotids/`, `scripts/` and `configs/`
(tracked plus untracked, ignored files excluded). Its base commit, uncommitted
paths and per-file hashes are written to SOURCE_STATE.json inside the bundle and
printed by the notebook, so the exact code can be traced even before it is
committed. Regenerate after committing to embed a clean revision.

Usage:
  python tools/build_discovery_notebook.py                       # notebooks/05_alert_discovery.ipynb
  python tools/build_discovery_notebook.py --job-dir artifacts/kaggle_jobs --username USER
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from build_kaggle_notebooks import code, markdown  # noqa: E402

PREPARED_SOURCE = 'redaabid/iot-prepare-cli'
DEFAULT_CHUNK = 'redaabid/iot-main-recon-s17'
DEFAULT_FIT = 'Recon_grouped_mask_s17_m30/b010'   # predeclared in the discovery brief
FIXED_DATE = (2026, 1, 1, 0, 0, 0)


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True)


def source_bundle():
    paths = sorted(set(git('ls-files', 'iotids', 'scripts', 'configs').split()) |
                   set(git('ls-files', '--others', '--exclude-standard', 'iotids', 'scripts', 'configs').split()))
    paths = [p for p in paths if (ROOT/p).is_file() and not p.endswith('.pyc')]
    dirty = sorted({line[3:] for line in git('status', '--porcelain', '--', 'iotids', 'scripts', 'configs').splitlines()})
    state = dict(base_revision=git('rev-parse', 'HEAD').strip(), uncommitted_paths=dirty,
                 files={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    result = io.BytesIO()
    with zipfile.ZipFile(result, 'w', zipfile.ZIP_DEFLATED) as archive:
        for p in paths:
            archive.writestr(zipfile.ZipInfo(p, date_time=FIXED_DATE), (ROOT/p).read_bytes(),
                             compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr(zipfile.ZipInfo('SOURCE_STATE.json', date_time=FIXED_DATE),
                         json.dumps(state, indent=2, sort_keys=True))
    return result.getvalue(), state


def cells(bundle, state, fit=DEFAULT_FIT, chunk=DEFAULT_CHUNK):
    digest = hashlib.sha256(bundle).hexdigest()
    encoded = base64.b64encode(bundle).decode('ascii')
    holdout = fit.split('_', 1)[0]
    name = fit.replace('/', '_')
    clean = 'clean commit' if not state['uncommitted_paths'] else \
        f"base commit plus {len(state['uncommitted_paths'])} uncommitted paths (hashes in SOURCE_STATE.json)"
    return [
        markdown(f'''# 5. Optional alert discovery on one frozen core fit
**Not part of the core zero-shot benchmark.** Groups the unfamiliar alerts of one already trained fit; it trains nothing and changes no core result.

Settings: **Accelerator None** (CPU is enough); Internet may stay off. Attach two notebook outputs with **Add Input -> Notebook Outputs**:
- `{PREPARED_SOURCE}` (prepared corpus);
- `{chunk}` (contains the fit `{fit}`, its cache provenance and session settings).

Steps: rebuild the temporary `{holdout}` cache exactly as the training session did, verify it against the saved provenance, export the discovery alerts (scores must reproduce the saved core predictions), group them with HDBSCAN, then compare clustering methods. Truth labels are read only after the label-free outputs are written.

Embedded source: {clean}.'''),
        code(f'''
from pathlib import Path
import base64, hashlib, io, json, os, subprocess, sys, zipfile

INPUT = Path(os.environ.get("DISCOVERY_INPUT", "/kaggle/input"))
TEMP = Path(os.environ.get("DISCOVERY_TEMP", "/kaggle/temp"))
WORKING = Path(os.environ.get("DISCOVERY_WORKING", "/kaggle/working"))
BUNDLE_SHA256 = "{digest}"
CODE = TEMP / ("alert-discovery-code-" + BUNDLE_SHA256[:12])
CODE.mkdir(parents=True, exist_ok=True)
bundle = base64.b64decode("{encoded}")
if hashlib.sha256(bundle).hexdigest() != BUNDLE_SHA256:
    raise RuntimeError("Embedded source checksum failed")
with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
    for member in archive.infolist():
        if not (CODE / member.filename).resolve().is_relative_to(CODE.resolve()):
            raise ValueError("Invalid source archive path")
    archive.extractall(CODE)
SOURCE_STATE = json.loads((CODE / "SOURCE_STATE.json").read_text())
print("Base commit:", SOURCE_STATE["base_revision"])
print("Uncommitted paths:", SOURCE_STATE["uncommitted_paths"] or "none")
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "scripts"))

def run_script(name, *arguments):
    subprocess.run([sys.executable, str(CODE / "scripts" / name), *map(str, arguments)], check=True, cwd=CODE)
'''),
        code(f'''
import platform, shutil, numpy, sklearn, torch
print("Python", platform.python_version(), "| torch", torch.__version__, "| numpy", numpy.__version__,
      "| sklearn", sklearn.__version__, "| CUDA", torch.cuda.is_available())
from sklearn.cluster import HDBSCAN  # needs scikit-learn >= 1.3
TEMP.mkdir(parents=True, exist_ok=True)
print("temp free:", round(shutil.disk_usage(TEMP).free / 1024**3, 1), "GiB")

FIT = "{fit}"
HOLDOUT = "{holdout}"
OUT = WORKING / "discovery" / "{name}"

prepared = [p.parent for p in INPUT.rglob("platform_manifest.json")
            if json.loads(p.read_text()).get("kind") == "unseen_iot_prepared"]
assert len(prepared) == 1, f"Attach exactly one prepared output; found {{prepared}}"
PREPARED = prepared[0]
runs = [p for p in INPUT.rglob(FIT) if (p / "best.pt").exists()]
assert len(runs) == 1, f"Attach the core chunk containing {{FIT}}; found {{runs}}"
RUN = runs[0]
CHUNK = RUN.parents[2]                       # .../<chunk>/runs/<pipeline>/<budget>
REFERENCE = CHUNK / "cache_provenance" / HOLDOUT
SESSION = json.loads((CHUNK / "session_identity.json").read_text())
reference_meta = json.loads((REFERENCE / "metadata.json").read_text())
fit_metrics = json.loads((RUN / "metrics.json").read_text())
assert SESSION["holdout"] == HOLDOUT and reference_meta["holdout"] == HOLDOUT
assert fit_metrics["cache_fingerprint"] == reference_meta["cache_fingerprint"], "Fit and saved cache provenance differ"
# The cache identity records the prepared path; it only matches when mounted where training saw it.
assert Path(reference_meta["prepared_metadata"]) == PREPARED / "metadata.json", \\
    (reference_meta["prepared_metadata"], PREPARED)
print("Prepared:", PREPARED)
print("Fit:", RUN)
print("Training session:", {{k: SESSION[k] for k in ["holdout", "seed", "max_train", "eval_cap"]}})
assert not OUT.exists() or not any(OUT.iterdir()), "Use a fresh output folder"
'''),
        markdown('''## Quick synthetic check of the discovery code
Synthetic sanity check only; it is not a result.'''),
        code('''
from iotids.discovery import cluster_alerts, discovery_mask
import numpy as np
ids = np.arange(100000)
assert 0.49 < discovery_mask(ids).mean() < 0.51
rng = np.random.default_rng(0)
points = np.vstack([rng.normal(c, .3, size=(200, 4)) for c in (0, 5)])
assert len(set(cluster_alerts(points)) - {-1}) == 2
print("discovery code imports and basic checks: OK")
'''),
        markdown(f'''## 1. Rebuild the temporary {holdout} cache
Same function and settings as the training session. A rebuild in another session can shift normalization statistics by floating-point roundoff; the export then audits it against the saved provenance (identical populations, at most 1e-14 drift).'''),
        code('''
from cache_holdout import cache_holdout
CACHE = TEMP / "discovery-cache" / HOLDOUT
if not (CACHE / "_SUCCESS").exists():
    cache_holdout(PREPARED, CACHE, HOLDOUT, SESSION["max_train"], SESSION["eval_cap"])
rebuilt = json.loads((CACHE / "metadata.json").read_text())
same = rebuilt["cache_fingerprint"] == reference_meta["cache_fingerprint"]
print("Cache fingerprint identical to training:", same)
print("Counts:", rebuilt["counts"])
'''),
        markdown('## 2. Export discovery alerts (label-free) and check reproduced scores'),
        code('''
run_script("export_discovery.py", "--run", RUN, "--cache", CACHE, "--prepared", PREPARED,
           "--output", OUT / "export", "--reference-cache", REFERENCE,
           "--device", "cuda" if torch.cuda.is_available() else "cpu")
manifest = json.loads((OUT / "export" / "manifest.json").read_text())
print("max |score - saved core score|:", manifest["max_abs_score_difference_vs_saved"])
print("cache lineage audit:", manifest["cache_lineage_audit"] or "not needed (identical fingerprint)")
print("discovery alerts:", manifest["discovery_alerts_total"], "-> exported", manifest["exported_alerts"])
'''),
        markdown('## 3. Group the alerts (HDBSCAN, fixed settings), then evaluate with the revealed labels'),
        code('''
run_script("cluster_alerts.py", "--export", OUT / "export", "--output", OUT / "groups",
           "--prepared-metadata", PREPARED / "metadata.json")
evaluation = json.loads((OUT / "groups" / "evaluation.json").read_text())
grouping = evaluation.get("grouping", {})
print("Settings:", evaluation.get("settings"))
print("Grouping:", json.dumps({k: v for k, v in grouping.items() if not isinstance(v, (list, dict))}, indent=2))
for policy, rows in evaluation.get("review", {}).items():
    print("Review", policy, ":", rows)
'''),
        markdown('## 4. Compare clustering methods (k from HDBSCAN, silhouette, BIC; three noise protocols)'),
        code('''
run_script("compare_clustering.py", "--export", OUT / "export", "--groups", OUT / "groups",
           "--output", OUT / "comparison")
print((OUT / "comparison" / "COMPARISON.md").read_text())
'''),
        markdown('## Figures'),
        code('''
from IPython.display import Image, display
for figure in ["groups/groups_map.png", "comparison/agreement_matrix.png", "comparison/method_metrics.png"]:
    if (OUT / figure).exists():
        print(figure); display(Image(filename=str(OUT / figure)))
(OUT / "SOURCE_STATE.json").write_text(json.dumps(SOURCE_STATE, indent=2))
print("Saved outputs:", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))
'''),
    ]


def write_notebook(path, notebook_cells):
    for i, cell in enumerate(notebook_cells):
        cell['id'] = hashlib.sha256((str(i)+''.join(cell['source'])).encode()).hexdigest()[:12]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(cells=notebook_cells, metadata=dict(
        kernelspec=dict(display_name='Python 3', language='python', name='python3'),
        language_info=dict(name='python')), nbformat=4, nbformat_minor=5), indent=2)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fit', default=DEFAULT_FIT)
    parser.add_argument('--chunk', default=DEFAULT_CHUNK, help='owner/slug of the core chunk output holding the fit')
    parser.add_argument('--notebook', type=Path, default=ROOT/'notebooks/05_alert_discovery.ipynb')
    parser.add_argument('--job-dir', type=Path, help='also write a private Kaggle job folder here (not pushed)')
    parser.add_argument('--username', help='Kaggle username owning the job (required with --job-dir)')
    args = parser.parse_args()
    bundle, state = source_bundle()
    notebook_cells = cells(bundle, state, args.fit, args.chunk)
    write_notebook(args.notebook, notebook_cells)
    print('notebook:', args.notebook)
    if args.job_dir:
        if not args.username:
            parser.error('--username is required with --job-dir')
        slug = 'iot-discovery-' + args.fit.split('/')[0].replace('_', '-').lower() + '-' + args.fit.split('/')[1]
        folder = args.job_dir/slug
        write_notebook(folder/'job.ipynb', cells(bundle, state, args.fit, args.chunk))
        metadata = dict(id=f'{args.username}/{slug}', title=slug, code_file='job.ipynb', language='python',
                        kernel_type='notebook', is_private=True, enable_gpu=False, enable_internet=False,
                        enable_tpu=False, dataset_sources=[], competition_sources=[],
                        kernel_sources=[PREPARED_SOURCE, args.chunk], model_sources=[])
        (folder/'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
        print('job folder:', folder)
    print('uncommitted paths embedded:', state['uncommitted_paths'] or 'none')


if __name__ == '__main__':
    main()
