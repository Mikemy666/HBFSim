"""Deterministic hotset ranks and held-out coverage with explicit ties."""


def ranked_experts(frequencies):
    return sorted(range(len(frequencies)),key=lambda expert:(-frequencies[expert],expert))


def coverage(counts,candidates):
    total=sum(counts)
    if total<=0:raise ValueError('hotset target has no activations')
    return sum(counts[e] for e in candidates)/total


def request_mean_frequency(request_counts):
    """Equal requests, each normalized by its own activation total."""
    import numpy as np
    rows=np.asarray(request_counts,dtype=float)
    totals=rows.sum(axis=-1,keepdims=True)
    if np.any(totals<=0):raise ValueError('training request/layer has no activations')
    return (rows/totals).mean(axis=0)
