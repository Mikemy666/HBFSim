"""Numerical reductions of audited cache and routing records."""
from collections import defaultdict


def decode_segments(batches, cache, startup_steps):
    decoded = [r for r in batches if r['phase'] == 'decode']
    counters = {r['batch']: r for r in cache}
    output = []
    for segment, selected in (('all', decoded), ('startup', decoded[:startup_steps]),
                              ('later', decoded[startup_steps:])):
        requested = sum(counters[int(r['batch'])]['requested_bytes'] for r in selected)
        hit = sum(counters[int(r['batch'])]['hit_bytes'] for r in selected)
        output.append(dict(segment=segment, decode_batches=len(selected),
                           requested_bytes=requested, hit_bytes=hit,
                           byte_hit_rate=None if not requested else hit/requested,
                           hbf_weight_fill_bytes=sum(int(r['hbf_weight_fill_bytes']) for r in selected),
                           mean_decode_batch_ms=None if not selected else
                           sum(float(r['batch_latency_ns']) for r in selected)/len(selected)/1e6))
    return output


def role_summary(rows, startup_steps):
    """Keep prefill state but summarize decode only; use actual token batch order."""
    decoded = [r for r in rows if r['phase'] == 'decode']
    batches = sorted({r['batch'] for r in decoded})
    roles = sorted({r['role'] for r in decoded})
    output = []
    for segment, selected in (('all', batches), ('startup', batches[:startup_steps]),
                              ('later', batches[startup_steps:])):
        for role in roles:
            group = [r for r in decoded if r['batch'] in selected and r['role'] == role]
            sums = {key: sum(r[key] for r in group) for key in
                    ('requested_bytes', 'hit_bytes', 'miss_requested_bytes', 'fill_bytes')}
            output.append(dict(segment=segment, role=role, decode_batches=len(selected), **sums,
                               byte_hit_rate=None if not sums['requested_bytes'] else sums['hit_bytes']/sums['requested_bytes']))
    return output


def route_locality(routes, prefill_tokens, distances=(1,2,4,8,16)):
    groups = defaultdict(dict)
    for row in routes:
        if row['token_index'] >= prefill_tokens:
            groups[row['request_id'], row['layer']][row['token_index']] = set(row['experts'])
    output = []
    for (request, layer), tokens in sorted(groups.items()):
        for distance in distances:
            pairs = [(a, tokens[t+distance]) for t,a in tokens.items() if t+distance in tokens]
            output.append(dict(request_id=request, layer=layer, distance=distance, valid_pairs=len(pairs),
                               jaccard=None if not pairs else sum(len(a&b)/len(a|b) for a,b in pairs)/len(pairs),
                               overlap_recall=None if not pairs else sum(len(a&b)/len(b) for a,b in pairs)/len(pairs)))
    return output
