"""Download only version-pinned CICIoT2023 CSVs and verify mirror identities."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]


def target_path(root, entry):
    relative = PurePosixPath(entry['relative_path'])
    if relative.is_absolute() or '..' in relative.parts or '\\' in str(relative):
        raise ValueError(f'Unsafe path in manifest: {relative}')
    target = (root / Path(*relative.parts)).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes output directory: {relative}')
    return target


def check_digest(entry, sha256, git_hash):
    if entry.get('sha256'):
        if sha256 != entry['sha256']:
            raise ValueError(f"SHA-256 mismatch: {entry['relative_path']}")
        return 'mirror_lfs_sha256'
    if entry.get('git_blob_oid'):
        if git_hash != entry['git_blob_oid']:
            raise ValueError(f"Git blob identity mismatch: {entry['relative_path']}")
        return 'mirror_git_blob_sha1'
    raise ValueError(f"No pinned content identity: {entry['relative_path']}")


def hashes_for_file(path):
    sha = hashlib.sha256()
    git_hash = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            sha.update(block)
            git_hash.update(block)
    return sha.hexdigest(), git_hash.hexdigest()


def fetch(entry, manifest, output):
    target = target_path(output, entry)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.stat().st_size != entry['bytes']:
            raise ValueError(f'Existing file has an unexpected size; investigate it before retrying: {target}')
        sha, git_hash = hashes_for_file(target)
        identity = check_digest(entry, sha, git_hash)
        return {'path': entry['relative_path'], 'bytes': target.stat().st_size,
                'sha256': sha, 'verification': identity, 'status': 'verified_existing'}
    url = (f"https://huggingface.co/datasets/{manifest['repo_id']}/resolve/"
           f"{manifest['revision']}/{quote(entry['path'], safe='/')}?download=true")
    partial = target.with_name(target.name + '.partial')
    sha = hashlib.sha256()
    git_hash = hashlib.sha1(f"blob {entry['bytes']}\0".encode())
    written = 0
    with requests.get(url, stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        with partial.open('wb') as handle:
            for block in response.iter_content(chunk_size=1024 * 1024):
                if block:
                    handle.write(block)
                    sha.update(block)
                    git_hash.update(block)
                    written += len(block)
    if written != entry['bytes']:
        raise ValueError(f"Size mismatch: {entry['relative_path']}: {written} != {entry['bytes']}")
    identity = check_digest(entry, sha.hexdigest(), git_hash.hexdigest())
    # Both resolved paths are inside the explicit output root; no existing target is replaced.
    if target.exists():
        raise RuntimeError(f'Another process created the target; rerun after it finishes: {target}')
    partial.rename(target)
    return {'path': entry['relative_path'], 'bytes': written, 'sha256': sha.hexdigest(),
            'verification': identity, 'status': 'downloaded'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'configs' / 'ciciot2023_manifest.json')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit-files', type=int)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or (args.limit_files is not None and args.limit_files < 1):
        parser.error('workers must be 1..8; limit-files must be positive')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    if len(manifest['revision']) != 40:
        parser.error('Manifest must pin a full repository commit')
    files = manifest['files'][:args.limit_files]
    if any(not x['path'].startswith('CSV/CSV/') or not x['path'].endswith('.csv') for x in files):
        parser.error('Only the specified per-attack CSV subtree is allowed')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"Pinned revision {manifest['revision']}: {len(files)} CSV files, "
          f"{sum(f['bytes'] for f in files) / 1e9:.3f} GB", flush=True)
    results, failures = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(fetch, entry, manifest, output): entry for entry in files}
        for done, job in enumerate(as_completed(jobs), 1):
            try:
                result = job.result()
                results.append(result)
                print(f"{done}/{len(files)} {result['status']}: {result['path']}", flush=True)
            except Exception as error:
                failure = {'path': jobs[job]['relative_path'], 'error': str(error)}
                failures.append(failure)
                print(f"ERROR {failure}", flush=True)
    receipt = {'repo_id': manifest['repo_id'], 'revision': manifest['revision'],
               'verified_files': sorted(results, key=lambda x: x['path']), 'failures': failures,
               'note': 'Content identities checked against the pinned third-party mirror, not an original-producer checksum.'}
    (output / 'download_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    if failures:
        raise SystemExit(f'{len(failures)} downloads failed. Rerun to recheck cached successes and retry missing files.')


if __name__ == '__main__':
    main()
