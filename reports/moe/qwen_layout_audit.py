#!/usr/bin/env python3
"""Audit address-only native contrasts and measured parent/resource metrics."""
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from workloads.moe.qwen.closed_loop import artifact,write_json
from workloads.moe.qwen.physical_layout import plane_pages
from reports.moe.qwen_reuse_distance import write_csv
from reports.moe.qwen_resource_events import union_duration


def load(path):return json.loads(path.read_text())


def compare(a,b):
    """Check every batch, including cache identities and nonexpert addresses."""
    checks=0
    if {p.name for p in (a/'weights-hbf-staged/batches').iterdir()}!={p.name for p in (b/'weights-hbf-staged/batches').iterdir()}:
        raise ValueError('batch populations differ')
    for left in sorted((a/'weights-hbf-staged/batches').iterdir()):
        right=b/'weights-hbf-staged/batches'/left.name
        x=load(left/'canonical.json');y=load(right/'canonical.json')
        x['schedule'].pop('not_before_ns');y['schedule'].pop('not_before_ns')
        if x!=y:raise ValueError('logical workload changed: '+left.name)
        x=load(left/'remap.json');y=load(right/'remap.json')
        for field in ('policy_overhead','state_after','logical_traffic_by_target','cumulative'):
            if x[field]!=y[field]:raise ValueError('cache or traffic changed: '+field+left.name)
        if len(x['hbf_read_origins'])!=len(y['hbf_read_origins']):raise ValueError('fill count changed')
        for u,v in zip(x['hbf_read_origins'],y['hbf_read_origins']):
            u=dict(u);v=dict(v)
            if u['role']=='moe/routed_expert_weights':u.pop('address');v.pop('address')
            if u!=v:raise ValueError('non-address origin changed')
        checks+=1
    x=load(a/'weights-hbf-staged/expert_layout.json')['records']
    y=load(b/'weights-hbf-staged/expert_layout.json')['records']
    if sorted((r['new_addr'],r['bytes']) for r in x)!=sorted((r['new_addr'],r['bytes']) for r in y):
        raise ValueError('expert storage extent set changed')
    if not any(u['new_addr']!=v['new_addr'] for u,v in zip(x,y)):raise ValueError('no address intervention')
    return checks


def analyze(run,selected_batch):
    root=run/'weights-hbf-staged';workflow=load(run/'workflow.json')
    with (root/'physical_heatmap.jsonl').open() as stream:geometry=json.loads(next(stream))
    if tuple(geometry[k] for k in ('stacks','channels_per_stack','dies_per_channel','planes_per_die','page_size_bytes'))!=(4,16,1,16,4096):
        raise ValueError('projection and entity parser require the locked 4x16x1x16 geometry')
    result=load(root/'result.json');session=result['final_execution']['session']
    setup=session['execution_options']['initial_hbf_logical_image']
    if setup['first_lpn']!=0:raise ValueError('projection requires zero-origin immutable image')
    if setup['mode']!='preloaded_mutable_dense':raise ValueError('projection requires dense preloaded image')
    records=load(root/'expert_layout.json')['records']
    static=[];static_pages=Counter()
    for r in records:
        v=plane_pages(r['new_addr'],r['bytes']);total=int(v.sum())
        static_pages.update({i:int(n) for i,n in enumerate(v)})
        if total*4096!=r['bytes']:raise ValueError('expert extent not whole pages')
        static.append(dict(layer=r['layer'],expert=r['expert'],logical_addr=r['new_addr'],bytes=r['bytes'],
            planes_touched=int((v>0).sum()),minimum_plane_pages=int(v.min()),maximum_plane_pages=int(v.max())))
    batches=list(sorted((root/'batches').iterdir()));total_ns=decode_ns=0.;latency_work=count=0
    all_decode_latencies=[];all_parents_observed=True
    selected=root/'batches'/f'{int(selected_batch):04d}'
    selected_completion=load(selected/'completion.json');remap=load(selected/'remap.json')
    origins={r['transaction_id']:r for r in remap['hbf_read_origins']}
    for batch in batches:
        c=load(batch/'completion.json');total_ns+=c['elapsed_ns']
        if c['transaction_latency_by_target']['HBF_LOGICAL']['write']['transactions']:
            raise ValueError('projection forbids image writes/remapping')
        if batch.name!='0000':
            decode_ns+=c['elapsed_ns'];m=c['transaction_latency_by_target']['HBF_LOGICAL']['read']
            count+=m['transactions'];latency_work+=m['latency_work_ns']
            observed_times={r['id']:r for r in c['observed_timings']}
            batch_origins=load(batch/'remap.json')['hbf_read_origins']
            if all(o['transaction_id'] in observed_times and 'arrival_ns' in observed_times[o['transaction_id']] for o in batch_origins):
                values=[observed_times[o['transaction_id']]['finish_ns']-observed_times[o['transaction_id']]['arrival_ns'] for o in batch_origins]
                if not math.isclose(sum(values),m['latency_work_ns'],rel_tol=1e-10,abs_tol=1e-3):raise ValueError('decode parent latency mismatch')
                all_decode_latencies.extend(values)
            else:all_parents_observed=False
    times={r['id']:r for r in selected_completion['observed_timings']}
    # Old observations omit arrival: explicitly report unavailable P95.
    latencies=None
    if all('arrival_ns' in times[key] for key in origins):
        latencies=[times[key]['finish_ns']-times[key]['arrival_ns'] for key in origins]
        if not math.isclose(sum(latencies),selected_completion['transaction_latency_by_target']['HBF_LOGICAL']['read']['latency_work_ns'],rel_tol=1e-10,abs_tol=1e-3):
            raise ValueError('parent latency observations do not conserve native sum')
    observed=defaultdict(Counter);intervals=defaultdict(list);wait=defaultdict(float)
    resource_intervals=defaultdict(list)
    with (root/'resource_events.jsonl').open() as stream:
        header=json.loads(next(stream))
        if header['schema']!='hbfsim.hbf_resource_events.v1':raise ValueError('unsupported resource events')
        for line in stream:
            event=json.loads(line)
            if event['batch']!=str(selected_batch):raise ValueError('unexpected event batch')
            key=event['transaction'];origin=origins[key]
            if event['name']=='wait_subarray':wait[origin['role']]+=event['end_ns']-event['start_ns']
            if event['category'] in ('flash_channel','sequencer','flash_array'):
                if event['start_ns']<selected_completion['batch_origin_ns']-1e-3 or event['end_ns']>selected_completion['finish_ns']+1e-3:
                    raise ValueError('selected service interval escapes batch window')
                resource_intervals[event['category'],event['entity']].append((event['start_ns'],event['end_ns']))
            if event['category']!='flash_array':continue
            m=re.fullmatch(r'stack(\d+)/ch(\d+)/die(\d+)/plane(\d+)/subarray(\d+)',event['entity'])
            stack,ch,die,plane,_=map(int,m.groups());index=((stack*16+ch)*1+die)*16+plane
            intervals[index].append((event['start_ns'],event['end_ns']))
            if event['name']=='user/array_read':observed[key][index]+=1
    mismatches=[]
    for key,origin in origins.items():
        expected=plane_pages(origin['address'],origin['bytes'])
        actual=observed[key]
        if any(actual[i]!=int(n) for i,n in enumerate(expected)):mismatches.append(key)
    if mismatches:raise ValueError(f'projection/event page mismatch for {len(mismatches)} parents, e.g. {mismatches[:3]}')
    canonical=load(selected/'canonical.json');by_object={r['object_id']:r for r in records}
    logical_pages=Counter();logical_requests=defaultdict(set)
    for op in canonical['operations']:
        if op['role']!='moe/routed_expert_weights':continue
        v=plane_pages(by_object[op['object_id']]['new_addr']+op['offset'],op['bytes'])
        logical_pages.update({i:int(n) for i,n in enumerate(v)})
        for i,n in enumerate(v):
            if n:logical_requests[i].add(op['id'])
    plane_rows=[]
    for plane in range(1024):
        user_pages=sum(v[plane] for v in observed.values())
        expert_pages=sum(v[plane] for key,v in observed.items() if origins[key]['role']=='moe/routed_expert_weights')
        busy=union_duration(intervals[plane])
        plane_rows.append(dict(plane=plane,selected_batch=int(selected_batch),static_expert_bytes=static_pages[plane]*4096,
            logical_expert_page_bytes=logical_pages[plane]*4096,logical_expert_operations=len(logical_requests[plane]),user_read_pages=user_pages,
            expert_read_pages=expert_pages,array_busy_union_ns=busy,
            array_utilization_in_batch=busy/selected_completion['elapsed_ns']))
    resources=[]
    for level,width in [('stack',256),('channel',16),('die',16),('plane',1)]:
        for begin in range(0,1024,width):
            indices=range(begin,begin+width)
            actual_parents={key for key,v in observed.items() if any(v[i] for i in indices)}
            expert_parents={key for key in actual_parents if origins[key]['role']=='moe/routed_expert_weights'}
            operations=set().union(*(logical_requests[i] for i in indices))
            resources.append(dict(level=level,resource_index=begin//width,
                static_expert_bytes=sum(static_pages[i] for i in indices)*4096,
                logical_expert_page_bytes=sum(logical_pages[i] for i in indices)*4096,
                logical_expert_operations=len(operations),hbf_user_parent_reads=len(actual_parents),
                hbf_expert_parent_reads=len(expert_parents),
                user_physical_page_bytes=sum(observed[key][i] for key in actual_parents for i in indices)*4096,
                expert_physical_page_bytes=sum(observed[key][i] for key in expert_parents for i in indices)*4096))
    busy_rows=[]
    for (category,entity),values in sorted(resource_intervals.items()):
        busy=union_duration(values);window=selected_completion['elapsed_ns']
        if busy>window+1e-3:raise ValueError('resource busy union exceeds batch wall time')
        busy_rows.append(dict(category=category,entity=entity,busy_union_ns=busy,window_ns=window,utilization=busy/window))
    critical=[]
    expert_ready=remap['expert_issue_diagnostic']['expert_ready']
    for layer in range(workflow['simulated_layers']):
        group=[r for r in expert_ready if by_object[r['object_id']]['layer']==layer]
        if any(r['transaction_id'] not in times for r in group):raise ValueError('expert terminal observation missing')
        finishes=[times[r['transaction_id']]['finish_ns'] for r in group]
        critical.append(dict(layer=layer,experts=len(group),
            last_expert_consumed_offset_ns=max(finishes)-selected_completion['batch_origin_ns'],
            first_to_last_expert_consumed_ns=max(finishes)-min(finishes)))
    p95=None if not latencies else sorted(latencies)[math.ceil(.95*len(latencies))-1]
    metric=dict(run=run.name,layout=workflow['expert_layout'],decode_steps=workflow['decode_steps'],
        decode_elapsed_ns=decode_ns,total_elapsed_ns=total_ns,decode_parent_reads=count,
        decode_parent_mean_latency_ns=latency_work/count if count else None,
        decode_parent_p95_latency_ns=sorted(all_decode_latencies)[math.ceil(.95*len(all_decode_latencies))-1] if all_parents_observed and all_decode_latencies else None,
        selected_batch=int(selected_batch),selected_elapsed_ns=selected_completion['elapsed_ns'],
        selected_parent_reads=len(origins),selected_parent_p95_latency_ns=p95,
        selected_parent_mean_latency_ns=None if not latencies else sum(latencies)/len(latencies),
        projected_parents_verified=len(origins),expert_wait_work_ns=wait['moe/routed_expert_weights'],
        array_busy_union_sum_ns=sum(r['array_busy_union_ns'] for r in plane_rows),
        average_busy_planes=sum(r['array_utilization_in_batch'] for r in plane_rows))
    return metric,static,plane_rows,resources,busy_rows,critical


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('matrix',type=Path)
    p.add_argument('--batch',default='1');p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    matrix=load(args.matrix/'matrix.json');completed=load(args.matrix/'completed.json')
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    executed_source=artifact(args.out/'analysis_source.py')
    checks=[];metrics=[];statics=[];planes=[];resources=[];busy=[];critical=[]
    for request in matrix['config']['requests']:
        prefix=request['name']
        for layout in matrix['config']['layouts']:
            if layout!='default':checks.append(dict(request=prefix,layout=layout,batches=compare(args.matrix/(prefix+'-default'),args.matrix/(prefix+'-'+layout))))
        for layout in matrix['config']['layouts']:
            run=args.matrix/(prefix+'-'+layout);metric,static,plane,resource,service,terminal=analyze(run,args.batch)
            metrics.append(metric);statics.extend(dict(run=run.name,**r) for r in static);planes.extend(dict(run=run.name,**r) for r in plane)
            resources.extend(dict(run=run.name,**r) for r in resource)
            busy.extend(dict(run=run.name,**r) for r in service)
            critical.extend(dict(run=run.name,**r) for r in terminal)
            print('audited layout',run.name,flush=True)
    write_csv(args.out/'native_metrics.csv',metrics);write_csv(args.out/'expert_extent_planes.csv',statics)
    write_csv(args.out/'selected_plane_load.csv',planes)
    write_csv(args.out/'selected_resource_load.csv',resources)
    write_csv(args.out/'selected_service_busy.csv',busy)
    write_csv(args.out/'selected_expert_terminal.csv',critical)
    write_json(args.out/'audit.json',dict(matrix=artifact(args.matrix/'matrix.json'),completed=artifact(args.matrix/'completed.json'),
        script=executed_source,projection_source=artifact(ROOT/'workloads/moe/qwen/physical_layout.py'),
        controls=checks,p95_definition='nearest-rank ceil(.95*N) of actual parent finish-arrival; unavailable without arrival',
        projection='zero-origin native dense image with no HBF writes; every user array page event verified by transaction and plane',
        scope='Qwen16 layers, fixed3 requests; no population/general-placement claims. Busy union includes mapping metadata; expert pages exclude metadata. Address interventions may also change mapping locality; not a plane-only counterfactual.',
        wait_interpretation='parallel accumulated waiting work, not causal critical-path delay'))


if __name__ == "__main__":
    main()
