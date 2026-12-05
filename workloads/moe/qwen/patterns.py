"""Phase-separated routing statistics; no storage timing assumptions."""
from collections import Counter, defaultdict
from itertools import combinations
from math import ceil


def profile(sample, distances=(1, 2, 4, 8, 16), window=32):
    groups = defaultdict(list)
    for record in sample.records:
        groups[record.request_id, record.phase, record.layer_id].append(record)
    popularity, summaries, locality, pairs, windows = [], [], [], [], []
    for (request, phase, layer), records in sorted(groups.items()):
        records.sort(key=lambda r: r.phase_token_index)
        base = dict(request_id=request, phase=phase, layer=layer)
        counts = Counter(e for r in records for e in r.expert_ids)
        n = len(records)
        for expert in range(sample.num_experts):
            popularity.append(dict(base, expert=expert, activation_count=counts[expert],
                                  activation_frequency=counts[expert] / n, valid_tokens=n))
        ranked = sorted((counts[e] for e in range(sample.num_experts)), reverse=True)
        total = sum(ranked)
        summaries.append(dict(base, valid_tokens=n, max_mean_ratio=ranked[0] / (total / sample.num_experts),
                              top10_share=sum(ranked[:ceil(sample.num_experts * .1)]) / total,
                              top20_share=sum(ranked[:ceil(sample.num_experts * .2)]) / total))
        co = Counter(pair for r in records for pair in combinations(sorted(r.expert_ids), 2))
        for i, j in combinations(range(sample.num_experts), 2):
            pairs.append(dict(base, expert_i=i, expert_j=j, count=co[i, j],
                              probability=co[i, j] / n, valid_tokens=n))
        if phase != 'decode':
            continue
        sets = {r.phase_token_index: set(r.expert_ids) for r in records}
        for distance in distances:
            overlaps = [(len(a & sets[t + distance]), len(a | sets[t + distance]),
                         len(sets[t + distance])) for t, a in sets.items() if t + distance in sets]
            locality.append(dict(base, distance=distance, valid_pairs=len(overlaps),
                                 jaccard=None if not overlaps else sum(i/u for i,u,k in overlaps)/len(overlaps),
                                 overlap_recall=None if not overlaps else sum(i/k for i,u,k in overlaps)/len(overlaps)))
        for start in range(0, sample.decode_tokens, window):
            selected = [r for r in records if start <= r.phase_token_index < start + window]
            hot = Counter(e for r in selected for e in r.expert_ids)
            for expert in range(sample.num_experts):
                windows.append(dict(base, window_start=start, valid_tokens=len(selected),
                                    expert=expert, activation_count=hot[expert]))
    return dict(p1_expert_popularity=popularity, p1_layer_summary=summaries,
                p1_hotspot_windows=windows, p2_cross_token_locality=locality,
                p3_coactivation_pairs=pairs)
