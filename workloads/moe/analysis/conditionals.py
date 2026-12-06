"""Activation conditionals with explicit row mass and zero-row conventions."""
from math import ceil


def joint_counts(left, right, experts):
    """Count every source×target selection, paired only by caller token rows."""
    import numpy as np
    a = np.asarray(left, dtype=np.int64)
    b = np.asarray(right, dtype=np.int64)
    if len(a) != len(b) or not len(a):
        raise ValueError('conditional token rows must have equal positive length')
    ids = a[:, :, None]*experts+b[:, None, :]
    joint = np.bincount(ids.ravel(), minlength=experts*experts).reshape(experts, experts)
    source = np.bincount(a.ravel(), minlength=experts)
    if int(joint.sum()) != len(a)*a.shape[1]*b.shape[1]:
        raise ValueError('cross-selection count conservation failed')
    if not np.array_equal(joint.sum(axis=1), source*b.shape[1]):
        raise ValueError('conditional row count conservation failed')
    return joint, source


def activation_probabilities(joint, source):
    """P(j selected | i selected), rows sum to target Top-k, unseen rows NaN."""
    import numpy as np
    output = np.full(joint.shape, np.nan)
    np.divide(joint, source[:, None], out=output, where=source[:, None] > 0)
    return output


def conditional_summary(joint, source):
    """CDF of decode-marginal top-1 source, ties deterministically by expert ID."""
    import numpy as np
    experts = len(source)
    top = int(np.argmax(source))
    row = joint[top]
    ordered = np.sort(row)[::-1]
    mass = int(row.sum())
    diagonal = float(np.trace(joint)/joint.sum())
    return dict(top1_source=top, top1_source_observations=int(source[top]),
        observed_source_experts=int(np.count_nonzero(source)),
        zero_source_fraction=float(np.count_nonzero(source == 0)/experts),
        diagonal_pair_mass=diagonal,
        **{f'conditional_top{percent}_mass': float(ordered[:ceil(experts*percent/100)].sum()/mass)
           for percent in (5, 10, 20, 50)},
        **{f'top1_cdf_at{percent}_activation_probability': float(
            row[np.argsort(-row, kind='stable')[:ceil(experts*percent/100)]].sum()/source[top])
           for percent in (20,)})


def spearman_arrays(left, right):
    """Average-tie Spearman including structural zero cells; NaNs removed jointly."""
    import numpy as np
    a = np.asarray(left, dtype=float).ravel()
    b = np.asarray(right, dtype=float).ravel()
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    if not len(a):
        return None

    def ranks(values):
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        positions = np.cumsum(counts)
        average = (positions-counts+positions-1)/2
        return average[inverse]

    a, b = ranks(a), ranks(b)
    a -= a.mean();b -= b.mean()
    denominator = float(np.sqrt(np.dot(a, a)*np.dot(b, b)))
    return None if denominator == 0 else float(np.dot(a, b)/denominator)
