"""Label-blind grouping of rejected alerts, review selection and post-hoc evaluation.

Optional downstream component (alert discovery). It never changes the core
detector. Everything before ``evaluate_*`` sees only observable quantities:
record IDs, frozen embeddings, novelty scores, nearest-known context and raw
feature values. Benchmark labels enter only the evaluation functions, after
cluster assignments and review lists have been fixed.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

NOISE = -1
DEFAULT_SALT = 20261217


def _splitmix64(values):
    z = np.asarray(values, dtype=np.uint64).copy()
    with np.errstate(over='ignore'):
        z += np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


def discovery_mask(record_ids, salt=DEFAULT_SALT):
    """Deterministic half split of prepared record IDs: True = discovery buffer.

    Depends only on the record ID and a fixed salt, so the split is fixed before
    any label or score is seen and the two buffers are disjoint by construction.
    """
    ids = np.asarray(record_ids, dtype=np.int64)
    if np.any(ids < 0):
        raise ValueError('Record IDs must be non-negative prepared-row indices')
    return (_splitmix64(ids.astype(np.uint64) ^ np.uint64(salt)) & np.uint64(1)) == 0


def uniform_cap(count, limit, seed):
    """Uniform sample of positions, independent of labels; sorted for stable IO."""
    if limit is None or limit <= 0 or count <= limit:
        return np.arange(count)
    return np.sort(np.random.default_rng(seed).choice(count, int(limit), replace=False))


def standardize(z, mean, scale):
    """The detector's own train-fitted embedding normalization."""
    return (np.asarray(z, dtype=np.float64) - np.asarray(mean)) / np.asarray(scale)


def fit_projection(train_z_scaled, variance=.9, max_components=32, seed=0):
    """PCA fitted on known-training embeddings only (never on alerts)."""
    train_z_scaled = np.asarray(train_z_scaled, dtype=np.float64)
    full = PCA(random_state=seed).fit(train_z_scaled)
    keep = int(np.searchsorted(np.cumsum(full.explained_variance_ratio_), variance) + 1)
    keep = max(2, min(keep, max_components, train_z_scaled.shape[1]))
    return PCA(n_components=keep, random_state=seed).fit(train_z_scaled)


def cluster_alerts(points, min_cluster_size=50, min_samples=10):
    """HDBSCAN with fixed, predeclared settings. Returns labels (-1 = noise)."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < max(2, min_cluster_size):
        return np.full(len(points), NOISE, dtype=np.int64)
    model = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                    metric='euclidean', copy=True)
    return model.fit_predict(points).astype(np.int64)


def cluster_order(labels, scores):
    """Label-free review priority: size x median novelty score, largest first."""
    clusters = [c for c in np.unique(labels) if c != NOISE]
    priority = {c: np.sum(labels == c) * float(np.median(scores[labels == c])) for c in clusters}
    return sorted(clusters, key=lambda c: (-priority[c], c))


def _diverse_order(points, limit=None):
    """Medoid-like point first, then farthest-point traversal (deterministic)."""
    limit = len(points) if limit is None else min(int(limit), len(points))
    center = points.mean(0)
    first = int(np.argmin(((points - center) ** 2).sum(1)))
    order, best = [first], ((points - points[first]) ** 2).sum(1)
    best[first] = -1
    while len(order) < limit:
        nxt = int(np.argmax(best))
        if best[nxt] < 0:
            break
        order.append(nxt)
        best = np.minimum(best, ((points - points[nxt]) ** 2).sum(1))
        best[order] = -1
    return order


def review_order(labels, points, scores, limit, per_cluster_cap=200):
    """Ordered positions to show an analyst; any budget is a prefix of this list.

    Round-robin over clusters by priority (medoid first, then diverse examples),
    then noise alerts by descending novelty score. Uses no labels.
    """
    labels, points, scores = np.asarray(labels), np.asarray(points), np.asarray(scores)
    queues = []
    for c in cluster_order(labels, scores):
        members = np.flatnonzero(labels == c)
        if len(members) > per_cluster_cap:
            # Deterministic: highest-score members keep the traversal cheap.
            members = members[np.argsort(-scores[members], kind='stable')[:per_cluster_cap]]
        queues.append(list(members[_diverse_order(points[members])]))
    order = []
    while len(order) < limit and any(queues):
        for queue in queues:
            if queue and len(order) < limit:
                order.append(int(queue.pop(0)))
    noise = np.flatnonzero(labels == NOISE)
    noise = noise[np.argsort(-scores[noise], kind='stable')]
    order.extend(int(i) for i in noise[:max(0, limit - len(order))])
    return np.asarray(order, dtype=np.int64)


def feature_profile(raw_cluster, raw_reference, names, top=5):
    """Most distinctive features of a group versus known training traffic.

    Robust z-score of the cluster median against the reference median/IQR, on a
    signed-log scale so rates and sizes are comparable. Descriptive only.
    """
    def slog(v):
        v = np.asarray(v, dtype=np.float64)
        return np.sign(v) * np.log1p(np.abs(v))
    cluster, reference = slog(raw_cluster), slog(raw_reference)
    ref_median = np.nanmedian(reference, 0)
    iqr = np.nanpercentile(reference, 75, 0) - np.nanpercentile(reference, 25, 0)
    spread = np.maximum(iqr, .1 * np.nanstd(reference, 0) + 1e-3)
    shift = (np.nanmedian(cluster, 0) - ref_median) / spread
    raw_median = np.nanmedian(np.asarray(raw_cluster, dtype=np.float64), 0)
    ref_raw = np.nanmedian(np.asarray(raw_reference, dtype=np.float64), 0)
    best = np.argsort(-np.abs(np.nan_to_num(shift)), kind='stable')[:top]
    return [dict(feature=names[j], direction='higher' if shift[j] > 0 else 'lower',
                 robust_shift=float(shift[j]), cluster_median=float(raw_median[j]),
                 known_training_median=float(ref_raw[j])) for j in best]


def describe_clusters(labels, points, scores, nearest_names, record_ids, raw, raw_reference,
                      feature_names, examples=3):
    """One label-free summary card per group (noise summarized as group -1)."""
    labels = np.asarray(labels)
    cards = []
    ordered = cluster_order(labels, scores) + ([NOISE] if np.any(labels == NOISE) else [])
    for rank, c in enumerate(ordered):
        members = np.flatnonzero(labels == c)
        names, counts = np.unique(np.asarray(nearest_names)[members], return_counts=True)
        context = {str(n): int(k) for n, k in sorted(zip(names, counts), key=lambda t: -t[1])}
        card = dict(group=int(c), name='noise' if c == NOISE else f'pattern_{rank + 1:03d}',
                    size=int(len(members)), share_of_alerts=float(len(members) / len(labels)),
                    novelty_median=float(np.median(scores[members])),
                    novelty_p90=float(np.percentile(scores[members], 90)),
                    nearest_known_context=context,
                    distinctive_features=feature_profile(raw[members], raw_reference, feature_names))
        if c != NOISE:
            pick = members[_diverse_order(points[members], examples)]
            card['example_record_ids'] = [int(record_ids[i]) for i in pick]
        cards.append(card)
    return cards


# ---------------------------------------------------------------- evaluation only

def _majority(values):
    names, counts = np.unique(values, return_counts=True)
    k = int(np.argmax(counts))
    return names[k], counts[k] / counts.sum()


def evaluate_grouping(labels, family, subtype, heldout):
    """Post-hoc agreement of fixed groups with benchmark labels.

    ``family``/``subtype`` are true names per alert; ``heldout`` marks records of
    the withheld family. Called only after groups and review lists are saved.
    """
    labels, family, subtype, heldout = map(np.asarray, (labels, family, subtype, heldout))
    n = len(labels)
    out = dict(alerts=int(n), heldout_alerts=int(heldout.sum()),
               false_alarm_alerts=int((~heldout).sum()))
    if not n:
        return dict(out, groups=0)
    clustered = labels != NOISE
    groups = [c for c in np.unique(labels) if c != NOISE]
    out.update(groups=len(groups), coverage=float(clustered.mean()),
               noise_fraction=float((~clustered).mean()))
    per_group, heldout_groups = [], []
    for c in groups:
        m = labels == c
        top_family, purity = _majority(family[m])
        share = float(heldout[m].mean())
        row = dict(group=int(c), size=int(m.sum()), majority_family=str(top_family),
                   family_purity=float(purity), heldout_share=share)
        if heldout[m].any():
            top_sub, sub_purity = _majority(subtype[m & heldout])
            row.update(majority_heldout_subtype=str(top_sub), heldout_subtype_purity=float(sub_purity))
        per_group.append(row)
        if share > .5:
            heldout_groups.append(c)
    in_heldout_groups = np.isin(labels, heldout_groups)
    out.update(
        heldout_majority_groups=len(heldout_groups),
        heldout_capture=float(in_heldout_groups[heldout].mean()) if heldout.any() else None,
        heldout_group_contamination=float((~heldout[in_heldout_groups]).mean()) if in_heldout_groups.any() else None,
        weighted_family_purity=float(sum(r['family_purity'] * r['size'] for r in per_group)
                                     / max(1, clustered.sum())) if per_group else None,
    )
    if clustered.sum() > 1:
        out.update(family_ari=float(adjusted_rand_score(family[clustered], labels[clustered])),
                   family_nmi=float(normalized_mutual_info_score(family[clustered], labels[clustered])))
    held_clustered = clustered & heldout
    if held_clustered.sum() > 1:
        out.update(subtype_ari=float(adjusted_rand_score(subtype[held_clustered], labels[held_clustered])),
                   subtype_nmi=float(normalized_mutual_info_score(subtype[held_clustered], labels[held_clustered])))
    by_subtype = {}
    for s in np.unique(subtype[heldout]):
        m = heldout & (subtype == s)
        lab = labels[m]
        non_noise = lab[lab != NOISE]
        dominant = _majority(non_noise) if len(non_noise) else (None, 0.)
        by_subtype[str(s)] = dict(alerts=int(m.sum()), noise_fraction=float((lab == NOISE).mean()),
                                  dominant_group=None if dominant[0] is None else int(dominant[0]),
                                  share_in_dominant_group=float(np.mean(lab == dominant[0])) if dominant[0] is not None else 0.)
    out['heldout_subtypes'] = by_subtype
    out['per_group'] = per_group
    return out


def simulate_review(order, labels, family, subtype, heldout, budgets):
    """Simulated analyst: reveals labels of the first ``budget`` reviewed alerts only.

    A group is confirmed as the new attack when most of its reviewed examples are
    held-out records. Every review counts against the budget, false alarms included.
    """
    order, labels, family, subtype, heldout = map(np.asarray, (order, labels, family, subtype, heldout))
    result = {}
    first_hit = np.flatnonzero(heldout[order]) if len(order) else np.array([])
    for budget in budgets:
        seen = order[:budget]
        row = dict(budget=int(budget), reviewed=int(len(seen)),
                   heldout_reviewed=int(heldout[seen].sum()),
                   heldout_subtypes_seen=sorted({str(s) for s in subtype[seen][heldout[seen]]}),
                   reviews_to_first_heldout=int(first_hit[0] + 1) if len(first_hit) and first_hit[0] < budget else None)
        confirmed = []
        for c in np.unique(labels[seen]):
            if c == NOISE:
                continue
            reviewed = seen[labels[seen] == c]
            if heldout[reviewed].mean() > .5:
                confirmed.append(c)
        covered = np.isin(labels, confirmed)
        covered[seen[heldout[seen]]] = True  # individually reviewed held-out alerts
        row.update(groups_confirmed_new=len(confirmed),
                   heldout_alerts_explained=float(covered[heldout].mean()) if heldout.any() else None,
                   false_alarms_wrongly_confirmed=int((covered & ~heldout).sum()))
        result[str(budget)] = row
    return result
