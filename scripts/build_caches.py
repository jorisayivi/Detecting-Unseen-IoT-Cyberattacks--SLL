"""Build the three full holdout caches used in the final study."""
import argparse
from pathlib import Path
from cache_holdout import cache_holdout

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--prepared', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--max-train', type=int, default=2000000)
args = parser.parse_args()
for holdout in ['Recon','Web','Mirai']:
    output = args.output/holdout
    if (output/'_SUCCESS').exists():
        print(f'Complete cache already exists: {output}', flush=True)
        continue
    cache_holdout(args.prepared, output, holdout, max_train=args.max_train)
