"""Type-aware masked MLP and mask policies with matched hidden-feature counts."""
from __future__ import annotations

import itertools

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class MaskPolicy:
    """Group masks versus unstructured masks, matched for every mask-count draw.

    The random-feature control samples a uniformly random subset conditional on
    the same hidden-feature count distribution. It is not Bernoulli masking.
    """
    def __init__(self, features, groups, fraction=.3, mode='grouped_mask', seed=17):
        if mode not in {'grouped_mask', 'independent_mask'}:
            raise ValueError('Unknown mask policy')
        self.features, self.mode, self.seed = list(features), mode, seed
        flat = [x for group in groups.values() for x in group]
        if len(flat) != len(set(flat)) or set(flat) != set(features):
            raise ValueError('Mask groups must cover each original feature exactly once')
        group_ids = [[self.features.index(name) for name in group] for group in groups.values() if group]
        if not 2 <= len(group_ids) <= 12:
            raise ValueError('Use between two and twelve nonempty groups')
        catalogue = []
        for choices in itertools.product([False, True], repeat=len(group_ids)):
            if not any(choices) or all(choices):
                continue
            mask = np.zeros(len(features), dtype=bool)
            for enabled, indices in zip(choices, group_ids):
                if enabled:
                    mask[indices] = True
            catalogue.append(mask)
        self.catalogue = np.stack(catalogue)
        counts = self.catalogue.sum(1)
        target = fraction * len(features)
        if not counts.min() < target < counts.max():
            raise ValueError('Requested mask fraction is outside this grouping policy support')
        lo, hi = -100., 100.
        for _ in range(70):
            tilt = (lo + hi) / 2
            log_weights = tilt * counts
            weights = np.exp(log_weights - log_weights.max())
            weights /= weights.sum()
            if weights @ counts < target:
                lo = tilt
            else:
                hi = tilt
        self.probabilities = weights
        self.expected_fraction = float(weights @ counts / len(features))
        self.expected_column_fractions = (weights @ self.catalogue).tolist()
        self._devices = {}

    def sample(self, batch, device):
        device = torch.device(device)
        key = str(device)
        if key not in self._devices:
            self._devices[key] = (
                torch.tensor(self.catalogue, device=device),
                torch.tensor(self.probabilities, dtype=torch.float32, device=device),
                torch.Generator(device=device).manual_seed(self.seed),
                torch.Generator(device=device).manual_seed(self.seed + 982451653),
            )
        catalogue, probabilities, size_generator, assignment_generator = self._devices[key]
        chosen = torch.multinomial(probabilities, batch, replacement=True, generator=size_generator)
        grouped = catalogue[chosen]
        if self.mode == 'grouped_mask':
            return grouped
        counts = grouped.sum(1, keepdim=True)
        random = torch.rand((batch, len(self.features)), device=device, generator=assignment_generator)
        rank = random.argsort(dim=1).argsort(dim=1)
        return rank < counts

    def description(self):
        return {'mode': self.mode, 'expected_fraction': self.expected_fraction,
                'group_policy_expected_column_mask_rates': self.expected_column_fractions,
                'count_control': 'same per-example hidden-count draws; uniformly random individual-feature subsets for the control',
                'note': 'Columnwise hiding probabilities may differ; measure realized coverage for each policy.'}


class TrafficModel(nn.Module):
    def __init__(self, state, n_classes, hidden=(256, 128), embedding=64, dropout=.1):
        super().__init__()
        self.state = state
        self.d = len(state['features'])
        self.cat = {int(k): len(values) + 1 for k, values in state['categorical'].items()}
        self.numeric = [j for j in range(self.d) if j not in self.cat]
        input_size = len(self.numeric) + sum(self.cat.values()) + 2 * self.d
        layers = []
        width = input_size
        for next_width in hidden:
            layers.extend([nn.Linear(width, next_width), nn.LayerNorm(next_width), nn.ReLU(), nn.Dropout(dropout)])
            width = next_width
        layers.extend([nn.Linear(width, embedding), nn.LayerNorm(embedding)])
        self.encoder = nn.Sequential(*layers)
        self.classifier = nn.Linear(embedding, n_classes)
        self.decoder = nn.Sequential(nn.Linear(embedding, hidden[-1]), nn.ReLU())
        self.numeric_head = nn.Linear(hidden[-1], self.d)
        self.category_heads = nn.ModuleDict({str(j): nn.Linear(hidden[-1], size) for j, size in self.cat.items()})

    def encode(self, x, missing=None, mask=None):
        missing = torch.zeros_like(x, dtype=torch.bool) if missing is None else missing
        mask = torch.zeros_like(x, dtype=torch.bool) if mask is None else mask
        values = [x[:, self.numeric].masked_fill(mask[:, self.numeric], 0.)]
        for j, size in self.cat.items():
            onehot = F.one_hot(x[:, j].long(), num_classes=size).to(x.dtype)
            values.append(onehot.masked_fill(mask[:, j:j+1], 0.))
        values.extend([mask.to(x.dtype), missing.to(x.dtype)])
        return self.encoder(torch.cat(values, dim=1))

    def classify(self, x, missing=None):
        z = self.encode(x, missing)
        return z, self.classifier(z)

    def reconstruct(self, x, missing, mask):
        z = self.encode(x, missing, mask)
        hidden = self.decoder(z)
        return {'numeric': self.numeric_head(hidden),
                'categorical': {key: head(hidden) for key, head in self.category_heads.items()}}


def reconstruction_loss(output, target, missing, mask, state):
    """Mean hidden-observed loss within each feature type; equal active-type weight."""
    valid = mask & ~missing
    losses = []
    for kind in ['continuous', 'bounded']:
        indices = state[kind]
        if not indices:
            continue
        include = valid[:, indices]
        if include.any():
            predictions = output['numeric'][:, indices]
            truth = target[:, indices]
            error = (predictions - truth).square() if kind == 'continuous' else F.binary_cross_entropy_with_logits(predictions, truth, reduction='none')
            losses.append(error[include].mean())
    cat_losses = []
    for key in state['categorical']:
        j = int(key)
        include = valid[:, j]
        if include.any():
            cat_losses.append(F.cross_entropy(output['categorical'][key][include], target[include, j].long()))
    if cat_losses:
        losses.append(torch.stack(cat_losses).mean())
    if not losses:
        return output['numeric'].sum() * 0.
    return torch.stack(losses).mean()
