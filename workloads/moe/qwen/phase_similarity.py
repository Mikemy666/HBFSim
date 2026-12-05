"""Prefill-only rankings evaluated on decode; no future data in candidates."""
from collections import Counter,defaultdict
from math import sqrt


def average_ranks(values):
    order=sorted(range(len(values)),key=lambda i:values[i])
    ranks=[0.]*len(values);start=0
    while start<len(order):
        end=start+1
        while end<len(order) and values[order[end]]==values[order[start]]:end+=1
        for i in order[start:end]:ranks[i]=(start+end-1)/2+1
        start=end
    return ranks


def spearman(left,right):
    if len(left)!=len(right):raise ValueError('rank populations differ')
    a=average_ranks(left);b=average_ranks(right)
    ma=sum(a)/len(a);mb=sum(b)/len(b)
    numerator=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    denominator=sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
    return None if denominator==0 else numerator/denominator


def phase_profile(sample, ks=(8,16,32), early_steps=16):
    groups=defaultdict(lambda:defaultdict(list))
    for r in sample.records:groups[r.request_id,r.layer_id][r.phase].append(r)
    rows=[];candidates=[]
    for (request,layer),phases in sorted(groups.items()):
        if not phases['prefill'] or not phases['decode']:raise ValueError('both phases required')
        pre=Counter(e for r in phases['prefill'] for e in r.expert_ids)
        ranking=sorted(range(sample.num_experts),key=lambda e:(-pre[e],e))
        for k in ks:
            if not 1<=k<=sample.num_experts:raise ValueError('candidate count out of bounds')
            for rank,e in enumerate(ranking[:k],1):
                candidates.append(dict(request_id=request,layer=layer,k=k,rank=rank,expert=e,prefill_count=pre[e]))
        for segment,decoded in [('all',phases['decode']),
                ('early',[r for r in phases['decode'] if r.phase_token_index<early_steps]),
                ('later',[r for r in phases['decode'] if r.phase_token_index>=early_steps])]:
            counts=Counter(e for r in decoded for e in r.expert_ids)
            total=sum(counts.values())
            rho=None if not total else spearman([pre[e] for e in range(sample.num_experts)],
                                               [counts[e] for e in range(sample.num_experts)])
            for k in ks:
                boundary=pre[ranking[k-1]]
                rows.append(dict(request_id=request,layer=layer,segment=segment,k=k,
                    prefill_tokens=len(phases['prefill']),decode_tokens=len(decoded),decode_activations=total,
                    spearman=rho,covered_activations=sum(counts[e] for e in ranking[:k]),
                    activation_recall=None if not total else sum(counts[e] for e in ranking[:k])/total,
                    uniform_expected_recall=k/sample.num_experts,
                    offline_hotset_recall=None if not total else sum(sorted(counts.values(),reverse=True)[:k])/total,
                    cutoff_tied_experts=sum(pre[e]==boundary for e in ranking),
                    unseen_candidates=sum(pre[e]==0 for e in ranking[:k])))
    return rows,candidates
