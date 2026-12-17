"""Verify the project environment on a Slurm-allocated GPU; save the evidence."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import socket
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path)
args = parser.parse_args()

import torch
result = {'host': socket.gethostname(), 'python': platform.python_version(), 'torch': torch.__version__,
          'torch_cuda_build': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
          'visible_gpu_count': torch.cuda.device_count(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
          'packages': {x: importlib.metadata.version(x) for x in ['numpy', 'pandas', 'scikit-learn', 'pyarrow', 'requests']}}
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    result.update({'gpu': props.name, 'gpu_bytes': props.total_memory,
                   'gpu_compute_capability': list(torch.cuda.get_device_capability(0))})
    x = torch.randn(512, 512, device='cuda')
    torch.cuda.synchronize()
    started = time.perf_counter()
    y = x @ x
    torch.cuda.synchronize()
    result['gpu_smoke_test'] = {'shape': list(y.shape), 'finite': bool(torch.isfinite(y).all()),
                                'seconds': time.perf_counter() - started}
print(json.dumps(result, indent=2))
if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
if not result['cuda_available']:
    raise SystemExit('No CUDA device visible. Run this diagnostic inside a GPU allocation.')
