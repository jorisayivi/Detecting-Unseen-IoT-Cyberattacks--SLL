"""Label-free comparison of clustering methods against the primary HDBSCAN grouping.

HDBSCAN is the predeclared primary method. The alternatives are robustness
checks, never a test-selected replacement. Every choice of the number of groups
uses no labels: HDBSCAN's own count, silhouette (k-means) or BIC (Gaussian
mixture).

Noise is the main difficulty: HDBSCAN leaves isolated alerts unassigned, while
k-means, GMM and Ward assign everything. Three noise protocols are produced:

  same_points    fit on HDBSCAN-clustered alerts only; HDBSCAN noise stays noise
  full           assign every alert (no noise)
  matched_noise  same noise fraction as HDBSCAN: the alerts farthest from their
                 centroid (k-means, Ward) or least likely (GMM) become noise
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from iotids.discovery import NOISE


def _kmeans(points, k, seed):
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(points)


def _matched_noise(labels, outlyingness, fraction):
    """Mark the ``fraction`` most outlying alerts as noise (deterministic ties)."""
    labels = labels.copy()
    count = int(round(fraction * len(labels)))
    if count:
        labels[np.argsort(-outlyingness, kind='stable')[:count]] = NOISE
    return labels


def _centroid_distance(points, labels, centers):
    return np.sqrt(((points - centers[labels]) ** 2).sum(1))


def choose_k_silhouette(points, k_range, seed, sample=3000):
    """k-means k maximizing silhouette on a fixed uniform subsample (no labels)."""
    rng = np.random.default_rng(seed)
    sub = points[rng.permutation(len(points))[:sample]]
    scores = {}
    for k in k_range:
        if k >= len(sub):
            break
        lab = KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(sub)
        if len(np.unique(lab)) > 1:
            scores[int(k)] = float(silhouette_score(sub, lab))
    best = max(scores, key=scores.get) if scores else None
    return best, scores


def choose_k_bic(points, k_range, seed, sample=5000):
    """Gaussian-mixture k minimizing BIC on a fixed uniform subsample (no labels)."""
    rng = np.random.default_rng(seed)
    sub = points[rng.permutation(len(points))[:sample]]
    scores = {}
    for k in k_range:
        if k >= len(sub):
            break
        gmm = GaussianMixture(k, covariance_type='full', random_state=seed, reg_covar=1e-4).fit(sub)
        scores[int(k)] = float(gmm.bic(sub))
    best = min(scores, key=scores.get) if scores else None
    return best, scores


def ward_labels(points, k, seed, sample=5000):
    """Ward linkage on a uniform subsample; remaining alerts go to the nearest centroid."""
    rng = np.random.default_rng(seed)
    take = np.sort(rng.permutation(len(points))[:sample])
    sub_labels = AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(points[take])
    centers = np.stack([points[take][sub_labels == c].mean(0) for c in range(k)])
    distances = ((points[:, None, :] - centers[None]) ** 2).sum(2)
    return distances.argmin(1), centers


def run_methods(points, hdbscan_labels, seed=2027, k_range=range(2, 26)):
    """All alternative groupings, keyed by method name. Uses no labels."""
    points = np.asarray(points, dtype=np.float64)
    hdb = np.asarray(hdbscan_labels)
    clustered = hdb != NOISE
    k_hdb = int(len(set(hdb[clustered].tolist())))
    noise_fraction = float((~clustered).mean()) if len(hdb) else 0.
    methods = {'hdbscan': dict(labels=hdb, k=k_hdb, noise_protocol='native', k_rule='density')}
    info = dict(k_hdbscan=k_hdb, hdbscan_noise_fraction=noise_fraction)
    if len(points) < 10:
        return methods, info

    if k_hdb >= 2:
        # same_points: k-means on HDBSCAN-clustered alerts only.
        same = np.full(len(points), NOISE)
        same[clustered] = _kmeans(points[clustered], k_hdb, seed).labels_
        methods['kmeans_khdb_same_points'] = dict(labels=same, k=k_hdb, noise_protocol='same_points',
                                                  k_rule='k from HDBSCAN')
        km = _kmeans(points, k_hdb, seed)
        methods['kmeans_khdb_full'] = dict(labels=km.labels_.copy(), k=k_hdb, noise_protocol='full',
                                           k_rule='k from HDBSCAN')
        methods['kmeans_khdb_matched_noise'] = dict(
            labels=_matched_noise(km.labels_, _centroid_distance(points, km.labels_, km.cluster_centers_), noise_fraction),
            k=k_hdb, noise_protocol='matched_noise', k_rule='k from HDBSCAN')
        ward, centers = ward_labels(points, k_hdb, seed)
        methods['ward_khdb_full'] = dict(labels=ward, k=k_hdb, noise_protocol='full', k_rule='k from HDBSCAN')
        methods['ward_khdb_matched_noise'] = dict(
            labels=_matched_noise(ward, _centroid_distance(points, ward, centers), noise_fraction),
            k=k_hdb, noise_protocol='matched_noise', k_rule='k from HDBSCAN')

    k_sil, sil_scores = choose_k_silhouette(points, k_range, seed)
    info['silhouette_by_k'] = sil_scores
    if k_sil:
        km = _kmeans(points, k_sil, seed)
        methods['kmeans_silhouette_full'] = dict(labels=km.labels_.copy(), k=k_sil, noise_protocol='full',
                                                 k_rule='silhouette')
        methods['kmeans_silhouette_matched_noise'] = dict(
            labels=_matched_noise(km.labels_, _centroid_distance(points, km.labels_, km.cluster_centers_), noise_fraction),
            k=k_sil, noise_protocol='matched_noise', k_rule='silhouette')

    k_bic, bic_scores = choose_k_bic(points, k_range, seed)
    info['bic_by_k'] = bic_scores
    if k_bic:
        gmm = GaussianMixture(k_bic, covariance_type='full', random_state=seed, reg_covar=1e-4).fit(points)
        lab = gmm.predict(points)
        methods['gmm_bic_full'] = dict(labels=lab, k=k_bic, noise_protocol='full', k_rule='BIC')
        methods['gmm_bic_matched_noise'] = dict(
            labels=_matched_noise(lab, -gmm.score_samples(points), noise_fraction),
            k=k_bic, noise_protocol='matched_noise', k_rule='BIC')
    return methods, info


def agreement(labels_a, labels_b):
    """ARI on alerts grouped by both methods, plus noise overlap (no labels needed)."""
    a, b = np.asarray(labels_a), np.asarray(labels_b)
    both = (a != NOISE) & (b != NOISE)
    noise_a, noise_b = a == NOISE, b == NOISE
    union = (noise_a | noise_b).sum()
    return dict(ari=float(adjusted_rand_score(a[both], b[both])) if both.sum() > 1 else None,
                shared_alerts=float(both.mean()) if len(a) else 0.,
                noise_jaccard=float((noise_a & noise_b).sum() / union) if union else None)


def agreement_matrix(methods):
    names = list(methods)
    matrix = np.full((len(names), len(names)), np.nan)
    details = {}
    for i, x in enumerate(names):
        for j, y in enumerate(names):
            result = agreement(methods[x]['labels'], methods[y]['labels'])
            if result['ari'] is not None:
                matrix[i, j] = result['ari']
            if i < j:
                details[f'{x} vs {y}'] = result
    return names, matrix, details


def hdbscan_noise_destination(methods, hdbscan_labels):
    """For full-assignment methods: how HDBSCAN noise spreads over their groups."""
    noise = np.asarray(hdbscan_labels) == NOISE
    out = {}
    for name, m in methods.items():
        if m['noise_protocol'] != 'full' or not noise.any():
            continue
        lab = m['labels']
        groups, counts = np.unique(lab[noise], return_counts=True)
        sizes = {int(g): int((lab == g).sum()) for g in groups}
        out[name] = dict(
            groups_receiving_noise=int(len(groups)),
            largest_share_of_noise=float(counts.max() / counts.sum()),
            mean_noise_share_within_receiving_groups=float(np.mean([c / sizes[int(g)] for g, c in zip(groups, counts)])))
    return out
