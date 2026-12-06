"""Finite-population permutation controls; never pair tokens across requests."""
from collections import Counter
import random


def recall_by_distance(choices, distances=(1, 2, 4, 8, 16)):
    """Target-set recall at each lag for one request and one physical layer."""
    k = len(choices[0])
    masks = [sum(1 << e for e in row) for row in choices]
    return {distance: (None if distance >= len(masks) else
                      sum((a & b).bit_count() for a, b in
                          zip(masks, masks[distance:])) / ((len(masks)-distance)*k))
            for distance in distances}


def permutation_expected_recall(choices):
    """Exact recall of two distinct uniformly drawn token rows, without replacement.

    Any positive lag after uniformly permuting the rows has this expectation.
    Each expert occurring f times contributes f*(f-1) ordered token pairs;
    this removes the invalid self-pairs in a with-replacement frequency baseline.
    """
    count = Counter(e for row in choices for e in row)
    tokens, k = len(choices), len(choices[0])
    return sum(f*(f-1) for f in count.values()) / (tokens*(tokens-1)*k)


def shuffled_layers(layers, seed):
    """Match Qwen route_transform's RNG order: all routed layers in numeric order.

    Move whole expert tuples, preserving their internal order as well as the
    per-layer expert-set multiset. Caller supplies only one request's decode.
    """
    rng = random.Random(seed)
    result = {}
    for layer in sorted(layers):
        choices = list(layers[layer])
        rng.shuffle(choices)
        result[layer] = choices
    return result


def bootstrap_mean(values, *, seed=20261206, draws=2000):
    """Pointwise percentile interval; input values are paired request effects."""
    rng = random.Random(seed)
    samples = sorted(sum(rng.choices(values, k=len(values)))/len(values)
                     for _ in range(draws))
    return dict(mean=sum(values)/len(values), ci025=samples[int(draws*.025)],
                ci975=samples[int(draws*.975)])
