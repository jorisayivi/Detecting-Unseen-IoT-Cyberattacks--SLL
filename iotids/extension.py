"""Tabular attention, contrastive geometry and complete-alert calibration.

The original MLP and its frozen experiments live in model.py. This module adds
independent components without changing their implementation or checkpoints.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from iotids.model import TrafficModel
from iotids.detection import calibrate


class FeatureTransformer(nn.Module):
    """A feature tokenizer followed by pre-normalized attention blocks.

Each original measurement is one token. Feature-specific weights/biases identify
columns; neither CSV row order nor arbitrary column adjacency denotes time.
"""
    def __init__(self, state, width=64, layers=2, heads=4, feedforward=256, dropout=.1):
        super().__init__()
        self.d = len(state['features'])
        self.categories = {int(k): len(v)+1 for k, v in state['categorical'].items()}
        self.value_weight = nn.Parameter(torch.empty(self.d, width))
        self.feature_bias = nn.Parameter(torch.empty(self.d, width))
        self.mask_value = nn.Parameter(torch.empty(self.d, width))
        self.missing_value = nn.Parameter(torch.empty(self.d, width))
        self.cls = nn.Parameter(torch.empty(1, 1, width))
        self.category_embeddings = nn.ModuleDict({str(j): nn.Embedding(n, width)
                                                  for j, n in self.categories.items()})
        block = nn.TransformerEncoderLayer(width, heads, feedforward, dropout,
                    activation='gelu', batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        for parameter in [self.value_weight, self.feature_bias, self.mask_value,
                          self.missing_value, self.cls]:
            nn.init.normal_(parameter, std=.02)
        # TransformerEncoder clones blocks. Initialize their matrices separately.
        for block in self.blocks.layers:
            for parameter in block.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)

    def forward(self, x, missing=None, mask=None):
        missing = torch.zeros_like(x, dtype=torch.bool) if missing is None else missing
        mask = torch.zeros_like(x, dtype=torch.bool) if mask is None else mask
        values = x.unsqueeze(-1) * self.value_weight
        for j in self.categories:
            values[:, j] = self.category_embeddings[str(j)](x[:, j].long())
        # The hidden value cannot affect its token; its feature identity remains.
        tokens = torch.where(mask.unsqueeze(-1), self.mask_value, values)
        tokens = tokens + self.feature_bias + missing.unsqueeze(-1) * self.missing_value
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), tokens], dim=1)
        return self.norm(self.blocks(tokens)[:, 0])


class TransformerTrafficModel(TrafficModel):
    """Same reconstruction/classification contract and 64-D export as the MLP."""
    def __init__(self, state, n_classes, width=64, layers=2, heads=4,
                 feedforward=256, dropout=.1):
        super().__init__(state, n_classes, embedding=width, dropout=dropout)
        self.encoder = FeatureTransformer(state, width, layers, heads, feedforward, dropout)

    def encode(self, x, missing=None, mask=None):
        return self.encoder(x, missing, mask)


def supervised_contrastive_loss(views, labels, temperature=.1, class_weights=None,
                                chunk_size=256):
    """Joint-fine-tuning adaptation of SupCon on normalized encoder embeddings.

views: [records, two-or-more dropout views, embedding dimensions]. All other
views of the same class are positives. Chunking limits each similarity matrix;
it preserves the exact full-batch objective and its gradients.
"""
    if views.ndim != 3 or views.shape[1] < 2 or len(views) == 0:
        raise ValueError('Supply a nonempty [B,V,D] tensor with at least two views')
    if labels.shape != (len(views),) or (labels < 0).any() or temperature <= 0 or chunk_size < 1:
        raise ValueError('Invalid labels, temperature or chunk size')
    z = F.normalize(torch.cat(views.unbind(1)), dim=1).float()
    y = labels.repeat(views.shape[1])
    total, normalizer = z.sum()*0., z.new_tensor(0.)
    columns = torch.arange(len(z), device=z.device)
    for start in range(0, len(z), chunk_size):
        end = min(start+chunk_size, len(z))
        logits = (z[start:end] @ z.T) / temperature
        diagonal = columns[None, :] == columns[start:end, None]
        logits = logits.masked_fill(diagonal, -torch.inf)
        positives = (y[start:end, None] == y[None, :]) & ~diagonal
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        per_anchor = -log_prob.masked_fill(~positives, 0.).sum(1) / positives.sum(1)
        weights = torch.ones_like(per_anchor) if class_weights is None else class_weights[y[start:end]]
        total = total + (per_anchor * weights).sum()
        normalizer = normalizer + weights.sum()
    return total / normalizer


def attack_probability(logits, benign_id):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] < 2 or not 0 <= benign_id < logits.shape[1]:
        raise ValueError('Invalid class logits or benign index')
    if not np.isfinite(logits).all():
        raise ValueError('Class logits must be finite')
    exp = np.exp(logits - logits.max(1, keepdims=True))
    return 1. - exp[:, benign_id]/exp.sum(1)


def fit_alert_rule(benign_novelty, benign_logits, benign_id, alpha=.01):
    """Split an empirical benign calibration budget evenly across two branches."""
    if not 0 < alpha < 1 or len(benign_novelty) != len(benign_logits):
        raise ValueError('Invalid alert budget or mismatched calibration rows')
    rule = dict(benign_id=int(benign_id), alpha=float(alpha), allocation='equal_half',
                novelty_threshold=calibrate(benign_novelty, alpha/2),
                attack_threshold=calibrate(attack_probability(benign_logits, benign_id), alpha/2),
                comparison='strict_greater', calibration_records=len(benign_logits))
    predicted = apply_alert_rule(benign_novelty, benign_logits, rule)
    rule['empirical_benign_alert_rate'] = float((predicted != benign_id).mean())
    if rule['empirical_benign_alert_rate'] > alpha + 1e-12:
        raise RuntimeError('Calibration union exceeded the allocated empirical budget')
    return rule


def apply_alert_rule(novelty, logits, rule):
    novelty, logits = np.asarray(novelty), np.asarray(logits)
    if len(novelty) != len(logits) or not np.isfinite(novelty).all():
        raise ValueError('Invalid novelty scores or row alignment')
    benign = rule['benign_id']
    confidence = attack_probability(logits, benign)
    attack_logits = logits.copy()
    attack_logits[:, benign] = -np.inf
    predicted = np.where(confidence > rule['attack_threshold'], attack_logits.argmax(1), benign)
    return np.where(novelty > rule['novelty_threshold'], logits.shape[1], predicted)
