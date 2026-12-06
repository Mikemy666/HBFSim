"""Coactivation controls with explicit token degrees and expert marginals."""
from collections import Counter
from math import ceil, comb
import random


def curveball_snapshots(choices, *, seed, trades_per_token=(5, 20)):
    """Randomize row memberships while preserving each row and column degree.

    Two rows keep their common experts and uniformly repartition their symmetric
    difference, retaining each row's original size. Snapshots are finite-chain
    sensitivity controls, NOT asserted independent uniform null samples.
    """
    rng = random.Random(seed)
    rows = [set(row) for row in choices]
    original = Counter(e for row in choices for e in row)
    previous = 0
    output = {}
    for multiplier in trades_per_token:
        target = multiplier*len(rows)
        for _ in range(previous, target):
            a, b = rng.sample(range(len(rows)), 2)
            common = rows[a] & rows[b]
            only_a, only_b = rows[a]-common, rows[b]-common
            pool = sorted(only_a | only_b)
            rng.shuffle(pool)
            rows[a] = common | set(pool[:len(only_a)])
            rows[b] = common | set(pool[len(only_a):])
        current = [tuple(sorted(row)) for row in rows]
        if (Counter(e for row in current for e in row) != original
                or [len(row) for row in current] != [len(row) for row in choices]):
            raise ValueError('degree-preserving randomization changed margins')
        output[multiplier] = current
        previous = target
    return output


def pair_counts(choices, experts):
    """Full unordered pair population, zeros included, in numpy triu order."""
    import numpy as np
    rows = np.asarray(choices, dtype=np.int64)
    i, j = np.triu_indices(rows.shape[1], 1)
    a, b = rows[:, i], rows[:, j]
    ids = np.minimum(a, b)*experts + np.maximum(a, b)
    matrix = np.bincount(ids.ravel(), minlength=experts*experts).reshape(experts, experts)
    counts = matrix[np.triu_indices(experts, 1)]
    if int(counts.sum()) != len(choices)*comb(rows.shape[1], 2):
        raise ValueError('pair count conservation failed')
    return counts


def concentration(counts):
    import numpy as np
    ordered = np.sort(counts)[::-1]
    total = int(ordered.sum())
    return dict(pair_occurrences=total, pair_population=len(counts),
                zero_fraction=float(np.count_nonzero(counts == 0)/len(counts)),
                **{f'top{percent}_share': float(ordered[:ceil(len(counts)*percent/100)].sum()/total)
                   for percent in (1, 5, 10, 20)},
                max_uniform_lift=float(ordered[0]*len(counts)/total),
                top10_forced_by_occurrences=ceil(len(counts)*.1) >= total)
