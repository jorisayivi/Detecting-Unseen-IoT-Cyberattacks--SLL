"""Group exported discovery alerts, pick review examples, then evaluate (CPU only).

Order of operations is fixed so labels cannot influence grouping:
  1. load label-free alerts and the known-training reference;
  2. project with PCA fitted on known-training embeddings; run HDBSCAN;
  3. write group cards, assignments and the ordered review list;
  4. only then open evaluation_truth.npz and write evaluation.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import sklearn

from iotids.discovery import (NOISE, cluster_alerts, describe_clusters, evaluate_grouping,
                              fit_projection, review_order, simulate_review, standardize)


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def run(export_dir, output, min_cluster_size=50, min_samples=10, variance=.9,
        budgets=(5, 20, 50), seed=2027, plot=True, prepared_metadata=None):
    export_dir, output = Path(export_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((export_dir/'manifest.json').read_text(encoding='utf-8'))
    alerts = np.load(export_dir/'discovery_alerts.npz')
    reference = np.load(export_dir/'reference.npz')
    feature_names = manifest.get('feature_names')
    if feature_names is None and prepared_metadata:
        feature_names = json.loads(Path(prepared_metadata).read_text(encoding='utf-8'))['features']
    if feature_names is None:
        feature_names = [f'feature_{j}' for j in range(alerts['raw_features'].shape[1])]
    known = manifest['known_classes']

    # ---- 1-3: label-blind ----------------------------------------------------
    mean, scale = reference['detector_mean'], reference['detector_scale']
    projection = fit_projection(standardize(reference['train_z'], mean, scale), variance, seed=seed)
    points = projection.transform(standardize(alerts['z'], mean, scale)) if len(alerts['z']) else \
        np.zeros((0, projection.n_components_))
    scores = alerts['novelty_score'].astype(np.float64)
    labels = cluster_alerts(points, min_cluster_size, min_samples)
    nearest_names = np.asarray([known[int(k)] for k in alerts['nearest_known']], dtype=str)
    cards = describe_clusters(labels, points, scores, nearest_names, alerts['record_id'],
                              alerts['raw_features'], reference['train_raw_features'], feature_names)
    max_budget = max(budgets) if budgets else 0
    order = review_order(labels, points, scores, max_budget)
    rng = np.random.default_rng(seed)
    baselines = dict(random=rng.permutation(len(labels))[:max_budget],
                     top_novelty=np.argsort(-scores, kind='stable')[:max_budget])
    np.savez_compressed(output/'assignments.npz', record_id=alerts['record_id'], group=labels,
                        projected=points.astype(np.float32))
    settings = dict(algorithm='HDBSCAN', min_cluster_size=min_cluster_size, min_samples=min_samples,
                    metric='euclidean', space='detector-standardized embedding, PCA fitted on known-training sample',
                    pca_components=int(projection.n_components_),
                    pca_explained_variance=float(projection.explained_variance_ratio_.sum()),
                    sklearn=sklearn.__version__, review_budgets=list(budgets), seed=seed)
    dump(output/'groups.json', dict(source=manifest['run'], holdout_hidden_from_grouping=True,
                                    settings=settings, alerts=int(len(labels)),
                                    discovery_alerts_total=manifest['discovery_alerts_total'],
                                    groups=int(len(set(labels.tolist()) - {NOISE})),
                                    noise=int(np.sum(labels == NOISE)), cards=cards))
    dump(output/'review_list.json', dict(
        rule='round-robin over groups by size x median novelty; medoid then diverse; then noise by score',
        record_ids=[int(alerts['record_id'][i]) for i in order],
        groups=[int(labels[i]) for i in order]))

    # ---- 4: evaluation only (labels revealed after everything above is saved) --
    truth = np.load(export_dir/'evaluation_truth.npz')
    if not np.array_equal(truth['record_id'], alerts['record_id']):
        raise ValueError('Truth file does not match exported alerts')
    family, subtype, heldout = truth['family'], truth['subtype'], truth['heldout'].astype(bool)
    no_groups = np.full(len(labels), NOISE)
    evaluation = dict(
        note='Simulated analyst: only reviewed alerts reveal labels. Not a core zero-shot metric.',
        holdout=manifest['holdout'], settings=settings,
        grouping=evaluate_grouping(labels, family, subtype, heldout),
        review=dict(grouped=simulate_review(order, labels, family, subtype, heldout, budgets),
                    random=simulate_review(baselines['random'], no_groups, family, subtype, heldout, budgets),
                    top_novelty=simulate_review(baselines['top_novelty'], no_groups, family, subtype, heldout, budgets)))
    dump(output/'evaluation.json', evaluation)
    if plot and len(labels) > 10:
        make_plot(points, labels, family, subtype, heldout, manifest['holdout'], output, seed,
                  names={c['group']: c['name'] for c in cards}, synthetic=bool(manifest.get('SYNTHETIC')))
    return evaluation


def make_plot(points, labels, family, subtype, heldout, holdout, output, seed, names=None,
              synthetic=False, limit=5000):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    names = names or {}
    take = np.random.default_rng(seed).permutation(len(points))[:limit]
    xy = TSNE(2, init='pca', random_state=seed, perplexity=min(30, max(5, len(take)//4))).fit_transform(points[take])
    truth = np.where(heldout, np.char.add(f'{holdout}: ', subtype.astype(str)), family.astype(str))[take]
    palette = list(plt.get_cmap('tab20').colors) + list(plt.get_cmap('tab20b').colors)
    # Saturated colours for groups; grey (tab10 index 7) is reserved for noise.
    group_palette = [c for i, c in enumerate(plt.get_cmap('tab10').colors) if i != 7] + \
        list(plt.get_cmap('Dark2').colors)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    groups = labels[take]
    noise = groups == NOISE
    axes[0].scatter(xy[noise, 0], xy[noise, 1], s=3, c='#d9d9d9', label='noise')
    for i, g in enumerate(sorted(set(groups.tolist()) - {NOISE})):
        m = groups == g
        axes[0].scatter(xy[m, 0], xy[m, 1], s=3, color=group_palette[i % len(group_palette)])
        cx, cy = np.median(xy[m], 0)
        axes[0].annotate(names.get(int(g), str(g)).replace('pattern_', 'P'), (cx, cy), fontsize=8,
                         ha='center', va='center', weight='bold',
                         bbox=dict(boxstyle='round,pad=.2', fc='white', ec='none', alpha=.8))
    axes[0].set_title('Groups found (label-blind); grey = noise')
    heldout_names = sorted({t for t in truth.tolist() if t.startswith(f'{holdout}: ')})
    other_names = sorted(set(truth.tolist()) - set(heldout_names))
    for i, name in enumerate(heldout_names + other_names):
        m = truth == name
        label = name if name in heldout_names else f'{name} (false alarm)'
        axes[1].scatter(xy[m, 0], xy[m, 1], s=3, color=palette[i % len(palette)], label=label)
    axes[1].set_title('True labels, revealed afterwards')
    axes[1].legend(markerscale=4, fontsize=7, loc='center left', bbox_to_anchor=(1, .5))
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    prefix = 'SYNTHETIC DEMO - ' if synthetic else ''
    fig.suptitle(f'{prefix}Discovery alerts, {holdout} withheld (t-SNE of {len(take):,} alerts)')
    fig.tight_layout()
    fig.savefig(output/'groups_map.png', dpi=160)
    fig.savefig(output/'groups_map.pdf')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--export', type=Path, required=True, help='output directory of export_discovery.py')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepared-metadata', type=Path, help='for real feature names in group cards')
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()
    result = run(args.export, args.output, plot=not args.no_plot, prepared_metadata=args.prepared_metadata)
    print(json.dumps({k: v for k, v in result['grouping'].items() if k not in ('per_group',)}, indent=2))
