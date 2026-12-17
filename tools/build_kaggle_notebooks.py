"""Generate self-contained notebooks with source from an explicit Git commit."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def markdown(text):return dict(cell_type='markdown',metadata={},source=text.strip().splitlines(True))
def code(text):return dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text.strip().splitlines(True))
def write(name,cells):
    for i,cell in enumerate(cells):
        cell['id']=hashlib.sha256((str(i)+''.join(cell['source'])).encode()).hexdigest()[:12]
    output=ROOT/'notebooks'/name;output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(dict(cells=cells,metadata=dict(
        kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),
        nbformat=4,nbformat_minor=5),indent=2)+'\n',encoding='utf-8')


def source_bundle(revision):
    # Git archive includes only tracked source, never credentials or local data.
    archived = subprocess.check_output(['git','-C',str(ROOT),'archive','--format=zip',revision,
        'iotids','scripts','configs','tests','tools','requirements-common.txt'])
    result = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(archived)) as original, zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED) as output:
        for name in sorted(original.namelist()):
            if not name.endswith('/'):
                output.writestr(zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0)),original.read(name),
                                compress_type=zipfile.ZIP_DEFLATED)
        output.writestr(zipfile.ZipInfo('SOURCE_REVISION',date_time=(2026,1,1,0,0,0)),revision+'\n')
    return result.getvalue()


def bootstrap_cell(revision, bundle):
    digest = hashlib.sha256(bundle).hexdigest()
    encoded = base64.b64encode(bundle).decode('ascii')
    return f'''
from pathlib import Path
import base64, hashlib, io, json, os, shutil, subprocess, sys, zipfile

CODE_REVISION = "{revision}"
BUNDLE_SHA256 = "{digest}"
CODE = Path("/kaggle/temp/unseen-iot-code-" + CODE_REVISION[:12])
CODE.parent.mkdir(parents=True, exist_ok=True)
# Compressed project source is embedded here; no GitHub login is needed.
bundle = base64.b64decode("{encoded}")
if hashlib.sha256(bundle).hexdigest() != BUNDLE_SHA256:
    raise RuntimeError("Embedded source checksum failed")
with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
    for member in archive.infolist():
        target = (CODE / member.filename).resolve()
        if not target.is_relative_to(CODE.resolve()):
            raise ValueError("Invalid source archive path")
    archive.extractall(CODE)
assert (CODE / "SOURCE_REVISION").read_text().strip() == CODE_REVISION
print("Code:", CODE_REVISION, "(embedded source verified; no GitHub login required)")

def run_script(name, *arguments):
    subprocess.run([sys.executable, str(CODE / "scripts" / name), *map(str, arguments)], check=True)
'''


def collector_cell():
    return '''
sys.path.insert(0, str(CODE / "scripts"))
from merge_kaggle_results import find_fits
fits, _ = find_fits([Path("/kaggle/input")], allow_transform_roundoff=True)
registry = json.loads((CODE / "configs" / "run_registry.json").read_text())
assert len(fits) == 105, "Attach all five final training outputs; do not report partial aggregates"
for path in fits.values():
    identity = json.loads((path.parent / "identity.json").read_text())
    if registry.get("training_source_sha256"):
        assert identity["code_sha256"] == registry["training_source_sha256"]
    if registry.get("frozen_training_config"):
        assert identity["config"] == registry["frozen_training_config"]
run_script("merge_kaggle_results.py", "--input", "/kaggle/input",
    "--scratch", "/kaggle/temp/merged-iot-runs", "--output", "/kaggle/working/final_results",
    "--allow-transform-roundoff")
summary = json.loads(Path("/kaggle/working/final_results/completion.json").read_text())
assert summary["completed_fits"] == 105 and summary["missing_fits"] == 0
assert summary["metric_rows"] == 393
print(json.dumps(summary, indent=2))
'''


def build(revision):
    if len(revision)!=40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('Supply a full Git commit hash')
    bootstrap=bootstrap_cell(revision,source_bundle(revision))
    diagnostics='''
import platform, shutil
from pathlib import Path
import torch, numpy, pandas, sklearn

Path("/kaggle/temp").mkdir(exist_ok=True)
print("Python:", platform.python_version(), "PyTorch:", torch.__version__)
print("NumPy:", numpy.__version__, "pandas:", pandas.__version__, "sklearn:", sklearn.__version__)
print("CUDA:", torch.cuda.is_available(), "GPU count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    device = torch.cuda.get_device_properties(i)
    print(i, device.name, round(device.total_memory / 1024**3, 1), "GiB")
for directory in ["/kaggle/temp", "/kaggle/working"]:
    print(directory, "free:", round(shutil.disk_usage(directory).free / 1024**3, 1), "GiB")
'''
    tests='''
subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(CODE / "tests"), "-v"], cwd=CODE, check=True)
'''
    attach='''
# Add Input -> Notebook Outputs -> attach the COMPLETED preparation notebook.
candidates = []
for path in Path("/kaggle/input").rglob("platform_manifest.json"):
    manifest = json.loads(path.read_text())
    if manifest.get("kind") == "unseen_iot_prepared":
        candidates.append(path.parent)
if len(candidates) != 1:
    raise RuntimeError(f"Attach exactly one completed preparation output. Found: {candidates}")
PREPARED = candidates[0]
metadata = json.loads((PREPARED / "metadata.json").read_text())
expected = json.loads((CODE / "configs" / "ciciot2023_manifest.json").read_text())
assert (PREPARED / "_SUCCESS").exists() and not metadata["subset_for_testing_only"]
assert metadata["source_revision"] == expected["revision"]
print("Prepared input:", PREPARED)
print("Source rows:", metadata["source_records"], "Retained unique rows:", metadata["retained_unique_records"])
'''
    write('01_prepare_data.ipynb',[
        markdown('''# 1. Prepare CICIoT2023 on CPU
Settings: **Accelerator None; Internet On**. This downloads the same pinned 309 CSVs on Kaggle, not on your laptop.

Run the short diagnostic/bootstrap/test cells first. Then choose **Save Version -> Save & Run All** to execute the long preparation once in the background and persist its output. Do not first run the long cell interactively and then rerun the entire notebook.

Temporary raw/ingest files stay in `/kaggle/temp`. Only the completed prepared arrays and provenance are saved to `/kaggle/working/prepared_v1`. No attack family is used to fit a model here.'''),
        code(diagnostics),code(bootstrap),code(tests),
        markdown('''## Long preparation cell
Start this through **Save & Run All**. Keep this notebook private or share it with the team as appropriate. Wait for successful completion before creating the GPU input attachment. A prepared-output capacity check and full schema/integrity checks stop execution on errors.'''),
        code('''
run_script("kaggle_prepare.py", "--scratch", "/kaggle/temp/unseen-iot-preparation", "--output", "/kaggle/working/prepared_v1")
'''),code('''
manifest = json.loads(Path("/kaggle/working/prepared_v1/platform_manifest.json").read_text())
print(json.dumps(manifest, indent=2))
''')])
    write('02_train_gpu.ipynb',[
        markdown('''# 2. Train one GPU study chunk
Settings: **GPU T4 x2; Internet On**. Attach the completed CPU preparation notebook's output through **Add Input**.

Default: **Recon / seed 17 / main study**. This runs two SSL pretraining checkpoints and nine neural fits, including all three label budgets. Two independent processes use the two GPUs. A small real-data GPU pilot runs first.

Keep 2,000,000 training records and the full eligible test population for the initial Kaggle study. Each chunk saves its models, predictions, provenance and logs. The 9-hour scheduler budget leaves headroom under Kaggle's documented 12-hour session limit. Queuing and actual runtime still need measuring.'''),
        code(diagnostics),code(bootstrap),code(attach),
        code('''
HOLDOUT = "Recon"       # Recon, Web, Mirai
SEED = 17               # 17, 29, 43
STUDY = "main"          # main; or ablations (Recon only)
MAX_TRAIN = 2_000_000
EVAL_CAP = 0            # 0 = every eligible test row; do not change silently
RESUME_RUNS = None      # Optional Path to a previous saved chunk's runs/ directory
OUT = Path(f"/kaggle/working/{STUDY}_{HOLDOUT}_s{SEED}")
assert torch.cuda.is_available(), "Enable GPU T4 x2 before starting"
'''),code(tests),
        markdown('''## Save and run
Name this notebook for its chunk, e.g. `iot-main-recon-s17`. Choose **Save Version -> Save & Run All**. When finished, check `session_summary.json`: a main chunk expects **9 fits**; an ablation chunk expects **5**. The global collector still lists the full study's 105 fits, so its missing count is expected for one chunk.

Create a separate notebook copy for each new holdout/seed so earlier outputs remain easy to attach. For continuation after a time limit, attach the previous output and set `RESUME_RUNS` to its `runs` folder. Completed stages are reused after identity checks; an interrupted training stage restarts.'''),
        code('''
arguments = ["--prepared", PREPARED, "--output", OUT,
    "--scratch", f"/kaggle/temp/iot-{HOLDOUT}", "--holdout", HOLDOUT,
    "--seed", SEED, "--study", STUDY, "--max-train", MAX_TRAIN,
    "--eval-cap", EVAL_CAP, "--workers", 2, "--hours", 9]
if RESUME_RUNS is not None:
    arguments += ["--resume-runs", RESUME_RUNS]
run_script("kaggle_session.py", *arguments)
'''),code('''
print((OUT / "session_summary.json").read_text())
''')])
    write('03_isolation_forest_cpu.ipynb',[
        markdown('''# 3. Isolation Forest baselines on CPU
Settings: **Accelerator None; Internet On**. Attach the completed preparation output. This notebook runs three seeds for one holdout without consuming a GPU session.

Create separate copies for Recon, Web and Mirai. Keep the same training cap and full test population as the GPU chunks. Each seed gets a 2.5-hour scheduling budget; interrupted fits are reported explicitly.'''),
        code(diagnostics),code(bootstrap),code(attach),code('HOLDOUT = "Recon"\nMAX_TRAIN = 2_000_000\nEVAL_CAP = 0'),
        code('''
for seed in [17, 29, 43]:
    run_script("kaggle_session.py", "--prepared", PREPARED,
        "--output", f"/kaggle/working/baseline_{HOLDOUT}_s{seed}",
        "--scratch", f"/kaggle/temp/iot-cpu-{HOLDOUT}", "--holdout", HOLDOUT,
        "--seed", seed, "--study", "baseline", "--max-train", MAX_TRAIN,
        "--eval-cap", EVAL_CAP, "--hours", 2.5, "--threads-per-worker", 4)
''')])
    write('04_collect_results.ipynb',[
        markdown('''# 4. Merge completed notebook results
Settings: **Accelerator None; Internet On**. Attach the final output of each completed training/baseline notebook, plus the preparation output if desired. Do not attach both an incomplete predecessor and its continuation unless their duplicate completed fits are identical.

This creates temporary links to predictions rather than copying many gigabytes into saved output. It rejects incompatible populations and conflicting duplicates. An explicit audit accepts only the documented <=1e-14 normalization roundoff when selected-index hashes and all other lineage fields match exactly. Original fingerprints and checkpoint-resume checks are preserved. Frozen source/configuration checks run before collection. Expected: **105 real fits and 393 detector rows**, excluding pilots and fixtures.'''),
        code(bootstrap),code(collector_cell())])
    print(f'Wrote four Kaggle notebooks pinned to {revision}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision',default=None)
    args=parser.parse_args()
    revision=args.revision or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    build(revision)
