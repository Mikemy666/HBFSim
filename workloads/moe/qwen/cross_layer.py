"""Adjacent-layer activation conditionals and chronological held-out coverage."""
from collections import Counter,defaultdict


def cross_layer_profile(sample, split=64, ks=(8,16,32), relation="layer"):
    if relation not in ("layer","token"):raise ValueError("unknown conditional relation")
    sequences=defaultdict(dict)
    for r in sample.records:
        if r.phase=='decode':sequences[r.request_id,r.layer_id][r.phase_token_index]=r.expert_ids
    conditionals=[];coverage=[]
    for request,layer in sorted(sequences):
        target_layer=layer+1 if relation=='layer' else layer
        if (request,target_layer) not in sequences:continue
        left=sequences[request,layer];right=sequences[request,target_layer]
        if relation=='token':
            left={t:experts for t,experts in left.items() if t+1 in right}
            right={t:right[t+1] for t in left}
        if set(left)!=set(right):raise ValueError('adjacent layers must share token positions')
        train=[t for t in sorted(left) if t+(relation=="token")<split];test=[t for t in sorted(left) if t+(relation=="token")>=split]
        if not train or not test:raise ValueError('both chronological partitions required')
        count=Counter();denom=Counter();marginal=Counter()
        for t in train:
            marginal.update(right[t])
            for i in left[t]:
                denom[i]+=1
                for j in right[t]:count[i,j]+=1
        for i in range(sample.num_experts):
            for j in range(sample.num_experts):
                conditionals.append(dict(request_id=request,source_layer=layer,target_layer=target_layer,relation=relation,
                    source_expert=i,target_expert=j,train_tokens=len(train),source_activations=denom[i],
                    joint_activations=count[i,j],conditional_activation_probability=None if not denom[i] else count[i,j]/denom[i]))
        baseline=sorted(range(sample.num_experts),key=lambda j:(-marginal[j],j))
        hits={k:0 for k in ks};base_hits={k:0 for k in ks};cold=0
        for t in test:
            cold+=sum(not denom[i] for i in left[t])
            # Explicit zero contribution for unseen sources; no hidden marginal fallback.
            scores={j:sum(count[i,j]/denom[i] for i in left[t] if denom[i]) for j in range(sample.num_experts)}
            ranking=sorted(range(sample.num_experts),key=lambda j:(-scores[j],j))
            for k in ks:
                if not 1<=k<=sample.num_experts:raise ValueError('candidate count out of range')
                hits[k]+=len(set(ranking[:k])&set(right[t]))
                base_hits[k]+=len(set(baseline[:k])&set(right[t]))
        total=sum(len(right[t]) for t in test)
        for k in ks:
            coverage.append(dict(request_id=request,source_layer=layer,target_layer=target_layer,relation=relation,k=k,
                train_tokens=len(train),test_tokens=len(test),test_activations=total,
                conditional_recall=hits[k]/total,marginal_hotset_recall=base_hits[k]/total,
                uniform_expected_recall=k/sample.num_experts,unseen_source_activations=cold))
    return conditionals,coverage
