"""Derive conventional metrics from verified, frozen benchmark evidence.

This is postprocessing, not training or threshold selection. Known-class metrics
precede novelty rejection. Unknown detection treats every known family as negative,
including known attacks, so its precision differs from malicious-alert precision.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


def divide(a, b):
    return a/b if b else 0.0


def count(rate, total):
    value = rate*total
    if not 0 <= rate <= 1 or not math.isclose(value, round(value), abs_tol=1e-5, rel_tol=0):
        raise ValueError('A saved rate does not reconstruct an integer count')
    return round(value)


def standard(fit):
    pipeline = fit['pipeline']
    row = dict(pipeline=pipeline['id'], holdout=pipeline['holdout'], seed=pipeline['seed'],
               method=pipeline['method'], label_fraction=fit['label_fraction'],
               study=pipeline.get('study'), mask_fraction=pipeline.get('mask_fraction'))
    name = 'isolation_forest' if row['method'] == 'isolation_forest' else 'prototype_1'
    m = fit['detectors'][name]
    nk, nu = m['test_known_records'], m['test_unknown_records']
    if min(nk, nu) <= 0:
        raise ValueError('Both known and unknown evaluation populations are required')
    tp = count(m['unknown_recall_at_benign_calibration_threshold'], nu)
    fp = count(m['known_rejection_rate'], nk)
    precision, recall = divide(tp, tp+fp), divide(tp, nu)
    row['unknown_detection'] = dict(positive='withheld family',
        negative='all known families including benign', tp=tp, fp=fp, fn=nu-tp, tn=nk-fp,
        precision=precision, recall=recall, f1=divide(2*precision*recall, precision+recall),
        accuracy=divide(tp+nk-fp, nk+nu), always_known_accuracy=divide(nk, nk+nu),
        auroc=m['unknown_auroc'], average_precision=m['unknown_average_precision'])
    row['benign_novelty_rejection_fpr'] = m['benign_rejection_fpr']
    if 'known_confusion_before_rejection' in m:
        cm = m['known_confusion_before_rejection']
        k, n = len(cm), sum(map(sum, cm))
        if n != nk or any(len(c) != k for c in cm):
            raise ValueError('Invalid known-family confusion matrix')
        classes = []
        for j in range(k):
            support, predicted, correct = sum(cm[j]), sum(v[j] for v in cm), cm[j][j]
            p, r = divide(correct, predicted), divide(correct, support)
            classes.append(dict(class_index=j, support=support, precision=p, recall=r,
                                f1=divide(2*p*r, p+r)))
        known = dict(accuracy=divide(sum(cm[j][j] for j in range(k)), n),
            macro_precision=statistics.mean(c['precision'] for c in classes),
            macro_recall=statistics.mean(c['recall'] for c in classes),
            macro_f1=statistics.mean(c['f1'] for c in classes), classes=classes,
            scope='Known test records; softmax classifier before novelty rejection')
        if not math.isclose(known['macro_f1'], m['known_macro_f1_before_rejection'], abs_tol=1e-12):
            raise ValueError('Reconstructed macro-F1 differs from the frozen metric')
        row['known_classification_before_rejection'] = known
        row['known_macro_f1_after_rejection'] = m['known_macro_f1_after_rejection']
        row['benign_total_alert_fpr'] = m['benign_total_alert_fpr']
        row['heldout_binary_malicious_recall'] = m['heldout_binary_malicious_recall']
    return row


def build(evidence, output):
    sources, fits = [], []
    for path in evidence:
        raw = Path(path).read_bytes()
        sources.append(dict(file=Path(path).name, sha256=hashlib.sha256(raw).hexdigest()))
        fits.extend(standard(f) for f in json.loads(raw)['fits'])
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), sources=sources,
        note='Postprocessing only; no retraining or threshold change. Unknown precision uses all known rejections as false positives. Classifier accuracy/precision/recall/F1 precede rejection.',
        fits=fits)
    Path(output).write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = build(args.evidence, args.output)
    print(f"Derived standard metrics for {len(result['fits'])} verified fits; models unchanged.")
