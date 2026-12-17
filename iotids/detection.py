"""Train-only prototypes and benign-only calibration for open-set evaluation."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             roc_auc_score)


class PrototypeDetector:
    def fit(self, z, labels, prototypes=1, seed=17):
        z = np.asarray(z, dtype=np.float64)
        self.mean = z.mean(0)
        self.scale = np.maximum(z.std(0), .05)
        scaled = (z - self.mean) / self.scale
        centers, classes = [], []
        for label in np.unique(labels):
            xx = scaled[labels == label]
            k = min(int(prototypes), len(xx))
            if k == 1:
                cc = xx.mean(0, keepdims=True)
            else:
                # Deterministic class-stratified clustering cap; never uses evaluation data.
                if len(xx) > 50000:
                    xx = xx[np.random.default_rng(seed + int(label)).choice(len(xx), 50000, replace=False)]
                cc = KMeans(k, n_init=5, random_state=seed).fit(xx).cluster_centers_
            centers.extend(cc)
            classes.extend([int(label)] * k)
        self.centers = np.asarray(centers)
        self.classes = np.asarray(classes)
        return self

    def score(self, z):
        scores, labels = np.empty(len(z), dtype=np.float32), np.empty(len(z), dtype=np.int16)
        for start in range(0, len(z), 4096):
            zz = (np.asarray(z[start:start+4096], dtype=np.float64) - self.mean) / self.scale
            distances = np.mean((zz[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
            nearest = distances.argmin(1)
            scores[start:start+len(zz)] = distances[np.arange(len(zz)), nearest]
            labels[start:start+len(zz)] = self.classes[nearest]
        return scores, labels

    def save(self, path):
        np.savez(path, mean=self.mean, scale=self.scale, centers=self.centers, classes=self.classes)


def calibrate(scores, alpha=.01):
    scores = np.asarray(scores)
    if len(scores) == 0 or not np.isfinite(scores).all():
        raise ValueError('Finite benign calibration scores are required')
    # Conservative empirical quantile; reject strictly above threshold (ties retained).
    return float(np.quantile(scores, 1-alpha, method='higher'))


def evaluate(known_scores, unknown_scores, known_y, predicted, benign_id, threshold,
             class_count):
    known_scores, unknown_scores = np.asarray(known_scores), np.asarray(unknown_scores)
    y = np.r_[np.zeros(len(known_scores)), np.ones(len(unknown_scores))]
    scores = np.r_[known_scores, unknown_scores]
    rejected = known_scores > threshold
    unknown_rejected = unknown_scores > threshold
    result = {
        'unknown_auroc': float(roc_auc_score(y, scores)),
        'unknown_average_precision': float(average_precision_score(y, scores)),
        'unknown_prevalence': float(y.mean()),
        'unknown_recall_at_benign_calibration_threshold': float(unknown_rejected.mean()),
        'known_rejection_rate': float(rejected.mean()),
        'benign_rejection_fpr': float(rejected[known_y == benign_id].mean()),
        'threshold': float(threshold), 'test_known_records': len(known_scores),
        'test_unknown_records': len(unknown_scores),
        'known_rejection_by_class': {
            str(k): float(rejected[known_y == k].mean()) for k in range(class_count)
            if np.any(known_y == k)
        },
    }
    if predicted is not None:
        predicted = np.asarray(predicted)
        after = np.where(rejected, class_count, predicted)
        result.update({
            'known_macro_f1_before_rejection': float(f1_score(known_y, predicted, labels=list(range(class_count)), average='macro', zero_division=0)),
            'known_macro_f1_after_rejection': float(f1_score(known_y, after, labels=list(range(class_count)), average='macro', zero_division=0)),
            'benign_total_alert_fpr': float(((predicted != benign_id) | rejected)[known_y == benign_id].mean()),
            'known_confusion_before_rejection': confusion_matrix(known_y, predicted, labels=list(range(class_count))).tolist(),
        })
        # Open-set F1 requires the unknown examples' classifier predictions too.
        # It is added by the caller when these are available, rather than guessed here.
    return result
