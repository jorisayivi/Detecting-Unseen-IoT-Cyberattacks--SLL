"""Audit tiny transform roundoff for aggregation; never rewrite training identity."""
import hashlib
import json
import math
from pathlib import Path

ROUNDING_ATOL = 1e-14
NUMERIC_FIELDS = ('mean', 'median', 'scale')
PARTS = {'train', 'dev', 'cal', 'test_known', 'test_unknown'}


def fingerprint(metadata, state):
    identity = {k:v for k,v in metadata.items() if k != 'cache_fingerprint'}
    return hashlib.sha256((json.dumps(identity, sort_keys=True)+json.dumps(state, sort_keys=True)).encode()).hexdigest()


def compare_lineage(left_meta, left_state, right_meta, right_state):
    """Accept only identical indexed populations and <=1e-14 normalization drift.

    All other transform fields and every metadata field except the fingerprint
    must match exactly. Both original fingerprints are independently recomputed.
    This is solely a postprocessing check, never a checkpoint-resume exception.
    """
    for meta, state in [(left_meta, left_state), (right_meta, right_state)]:
        if fingerprint(meta, state) != meta['cache_fingerprint']:
            raise ValueError('Cache lineage fingerprint does not match its saved metadata/transform')
        hashes = meta.get('selected_index_sha256', {})
        if set(hashes) != PARTS or any(len(v) != 64 or any(c not in '0123456789abcdef' for c in v) for v in hashes.values()):
            raise ValueError('Exact selected-index hashes are required for all five populations')
    left = {k:v for k,v in left_meta.items() if k != 'cache_fingerprint'}
    right = {k:v for k,v in right_meta.items() if k != 'cache_fingerprint'}
    if left != right:
        raise ValueError('Cache populations or preparation/configuration metadata differ')
    if ({k:v for k,v in left_state.items() if k not in NUMERIC_FIELDS}
            != {k:v for k,v in right_state.items() if k not in NUMERIC_FIELDS}):
        raise ValueError('Non-normalization transform fields differ')
    differences = {}
    for field in NUMERIC_FIELDS:
        a, b = left_state[field], right_state[field]
        if len(a) != len(b) or not a:
            raise ValueError('Normalization vectors have different or empty dimensions')
        if any(not math.isfinite(float(v)) for v in a+b):
            raise ValueError('Normalization values must be finite')
        delta = max(abs(x-y) for x,y in zip(a,b))
        if delta > ROUNDING_ATOL:
            raise ValueError('Normalization differences exceed the explicit roundoff tolerance')
        if a != b:
            differences[field] = delta
    return dict(holdout=left_meta['holdout'], fingerprints=[left_meta['cache_fingerprint'], right_meta['cache_fingerprint']],
        selected_populations_identical=True, other_metadata_identical=True,
        other_transform_fields_identical=True, normalization_absolute_tolerance=ROUNDING_ATOL,
        max_absolute_difference_by_field=differences,
        note='Aggregation-only audit. Original fingerprints, files and checkpoint-resume checks are preserved.')


def load_lineage(directory, holdout):
    for parent in [Path(directory), *Path(directory).parents]:
        root = parent/'cache_provenance'/holdout
        if (root/'metadata.json').exists() and (root/'transform.json').exists():
            return json.loads((root/'metadata.json').read_text()), json.loads((root/'transform.json').read_text())
    raise ValueError('Saved cache metadata and transform are required to audit normalization roundoff')
