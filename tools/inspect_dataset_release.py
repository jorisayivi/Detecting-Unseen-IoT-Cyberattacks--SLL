"""Read public mirror metadata and bounded CSV previews; no full data download."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
REPO = 'bencorn/CIC-IoT-2023'
PREFIX = 'CSV/CSV/'
session = requests.Session()
metadata = session.get(f'https://huggingface.co/api/datasets/{REPO}', timeout=30)
metadata.raise_for_status()
revision = metadata.json()['sha']
url = f'https://huggingface.co/api/datasets/{REPO}/tree/{revision}/CSV/CSV?recursive=true&limit=1000'
entries = []
while url:
    response = session.get(url, timeout=30)
    response.raise_for_status()
    entries.extend(response.json())
    url = response.links.get('next', {}).get('url')
files = []
for entry in entries:
    if entry['type'] != 'file' or not entry['path'].startswith(PREFIX):
        continue
    if not entry['path'].lower().endswith('.csv'):
        continue
    lfs = entry.get('lfs') or {}
    files.append({'path': entry['path'], 'relative_path': entry['path'][len(PREFIX):],
                  'bytes': entry['size'], 'sha256': lfs.get('oid'), 'git_blob_oid': entry.get('oid')})
assert files, 'No CSV records found'
manifest = {'repo_id': REPO, 'revision': revision, 'prefix': PREFIX,
            'source': 'https://huggingface.co/datasets/bencorn/CIC-IoT-2023',
            'role': 'third-party mirror; equivalence to original release not established',
            'file_count': len(files), 'total_bytes': sum(x['bytes'] for x in files),
            'files': sorted(files, key=lambda x: x['path'])}
(ROOT / 'configs').mkdir(exist_ok=True)
(ROOT / 'configs' / 'ciciot2023_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
preview_dir = ROOT / 'dataset_preview'
preview_dir.mkdir(exist_ok=True)
for family, fragment in [('benign', '/Benign_Final/'), ('recon', '/Recon-PortScan/')]:
    chosen = next(x for x in files if fragment in x['path'])
    target = f'https://huggingface.co/datasets/{REPO}/resolve/{revision}/{quote(chosen["path"], safe="/")}'
    with session.get(target, stream=True, timeout=(20, 90), headers={'Range': 'bytes=0-65535'}) as response:
        response.raise_for_status()
        raw = response.raw.read(65536)
    # Keep only complete lines. This is deliberately a preview, not a random sample.
    raw = raw[:raw.rfind(b'\n') + 1]
    (preview_dir / (family + '_preview.csv')).write_bytes(raw)
    (preview_dir / (family + '_source.json')).write_text(json.dumps({
        'repo_id': REPO, 'revision': revision, 'path': chosen['path'],
        'preview_bytes': len(raw), 'sha256_preview': hashlib.sha256(raw).hexdigest(),
        'selection': 'first at most 65536 bytes, complete lines only; not a random sample'
    }, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in manifest.items() if k != 'files'}, indent=2))
print('Headers:')
for path in preview_dir.glob('*.csv'):
    print(path.name, path.read_text(encoding='utf-8-sig').splitlines()[0])
