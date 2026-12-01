"""Reduced distinguishing sets and weighted location-loss classes."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from .packed_distinctions import PackedDistinctions


def _minimal_sets(masks):
    retained = []
    for mask in sorted(masks, key=lambda m: (bin(m).count("1"), m)):
        if not any((mask & smaller) == smaller for smaller in retained):
            retained.append(mask)
    return tuple(retained)


class AggregatedLoss:
    """Evaluate group losses and select a tight affine term for each class."""

    def __init__(self, separability, probabilities):
        n_scenarios, n_events, _, n_sensors = separability.shape
        weights = {}
        reductions = {}
        within_terms = 0
        is_packed = isinstance(separability, PackedDistinctions)
        for i, probability in enumerate(probabilities):
            packed = separability.bits[i] if is_packed else np.packbits(separability[i], axis=-1, bitorder="little")
            for event, row in enumerate(packed):
                masks = frozenset(int.from_bytes(data, "little")
                                  for other, data in enumerate(row) if other != event)
                if is_packed:
                    family = _minimal_sets(masks)
                else:
                    if masks not in reductions:
                        reductions[masks] = _minimal_sets(masks)
                    family = reductions[masks]
                within_terms += len(family)
                weights[family] = weights.get(family, 0.0) + probability

        self.statistics = {
            "original_comparisons": n_scenarios * n_events * (n_events - 1),
            "reduced_comparisons": within_terms,
            "aggregated_comparisons": sum(map(len, weights)),
            "loss_classes": len(weights),
        }
        self.fixed_loss = weights.pop((0,), 0.0)
        weights.pop((), None)  # A location with no alternative has zero loss.
        families = list(weights)
        self.weights = np.asarray(list(weights.values()), dtype=float)
        masks = sorted({mask for family in families for mask in family})
        index = {mask: i for i, mask in enumerate(masks)}
        self.sensors = [np.array([i for i in range(n_sensors) if mask & (1 << i)],
                                 dtype=int) for mask in masks]
        lengths = [len(row) for row in self.sensors]
        columns = np.concatenate(self.sensors) if masks else np.empty(0, dtype=int)
        self.incidence = csr_matrix((np.ones(len(columns)), columns,
                                     np.cumsum([0] + lengths)),
                                    shape=(len(masks), n_sensors))

        grouped = {}
        for k, family in enumerate(families):
            grouped.setdefault(family[:2], []).append(k)
        self.members = [np.asarray(ids) for ids in grouped.values()]
        self.anchors = [[index[d] for d in key] for key in grouped]
        self.group_weights = np.asarray([self.weights[ids].sum() for ids in self.members])
        self.group_of = np.empty(len(families), dtype=int)
        for group, members in enumerate(self.members):
            self.group_of[members] = group

        # Consecutive entries in set_ids belong to one class, in its tie-breaking order.
        self.lengths = np.array([len(f) for f in families], dtype=int)
        self.starts = np.cumsum(self.lengths) - self.lengths
        self.set_ids = np.array([index[d] for f in families for d in f], dtype=int)
        self.positions = np.arange(len(self.set_ids))
        self.statistics.update(variable_groups=len(grouped),
                               initial_group_rows=sum(map(len, self.anchors)),
                               fixed_expected_loss=self.fixed_loss)

    def evaluate(self, x):
        """Return group values, active classes and first minimizing sets."""
        if not len(self.weights):
            return np.empty(0), np.empty(0, dtype=bool), np.empty(0, dtype=int)
        coverage = (self.incidence @ x)[self.set_ids]
        minimum = np.minimum.reduceat(coverage, self.starts)
        # Discard nonminimizers, then take the first minimizing position in each class.
        first = np.minimum.reduceat(
            np.where(coverage == np.repeat(minimum, self.lengths),
                     self.positions, len(coverage)), self.starts)
        losses = np.maximum(1.0 - minimum, 0.0)
        values = np.bincount(self.group_of, self.weights * losses,
                             minlength=len(self.members))
        return values, losses > 0, self.set_ids[first]

    def cut(self, group, active, witnesses):
        """Return intercept and sensor coefficients of the group lower bound."""
        members = self.members[group]
        selected = members[active[members]]
        coefficients = np.zeros(self.incidence.shape[1])
        for k in selected:
            coefficients[self.sensors[witnesses[k]]] += self.weights[k]
        return self.weights[selected].sum(), coefficients
