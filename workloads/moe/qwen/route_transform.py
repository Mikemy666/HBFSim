"""Controlled routes preserve phases and move only whole decode expert sets."""
from collections import defaultdict, Counter
from dataclasses import replace
import random


def transform(sample, mode, seed=1):
    if mode not in ('real', 'fixed', 'shuffled'):
        raise ValueError(mode)
    if mode == 'real':
        return sample
    rng = random.Random(seed)
    groups = defaultdict(list)
    records = list(sample.records)
    for i, record in enumerate(records):
        if record.phase == 'decode':
            groups[record.request_id, record.layer_id].append(i)
    for key in sorted(groups):
        indices = sorted(groups[key], key=lambda i: records[i].phase_token_index)
        choices = [records[i].expert_ids for i in indices]
        if mode == 'fixed':
            choices = [choices[0]] * len(choices)
        else:
            before = Counter(tuple(sorted(e)) for e in choices)
            rng.shuffle(choices)
            assert before == Counter(tuple(sorted(e)) for e in choices)
        for i, experts in zip(indices, choices):
            records[i] = replace(records[i], expert_ids=experts)
    return replace(sample, records=tuple(records))
