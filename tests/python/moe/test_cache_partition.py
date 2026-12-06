"""Partition budgets, native fill/consume fences and independent replay."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT));sys.path.insert(1,str(ROOT.parent/'ServeLoop'))
from workloads.moe.qwen.cache_partition import descriptor_nonexpert_budget,PartitionedWeightCache
from hbfsim_client.transaction_protocol import HbfGeometry


class PartitionUnitTests(unittest.TestCase):
    def setUp(self):
        self.geometry=HbfGeometry(stacks=1,channels_per_stack=1,dies_per_channel=1,
            planes_per_die=1,blocks_per_plane=128,pages_per_block=128,page_size_bytes=4096)
        self.objects={'e':SimpleNamespace(kind='expert_weight'), 'f':SimpleNamespace(kind='lm_head')}
        self.events=[]

    def cache(self,fixed=8192):
        return PartitionedWeightCache(begin=0x100000,capacity=16384,chunk_bytes=4096,
            geometry=self.geometry,nonexpert_bytes=fixed,objects=self.objects)

    def read(self,cache,name,index):
        def emit(**kwargs):
            identifier=f'tx{len(self.events)}';self.events.append(dict(id=identifier,**kwargs));return identifier
        return cache.read(placed=SimpleNamespace(object_id=name,addr=0x400000 if name=='e' else 0x800000,bytes=16384),
            offset=index*4096,byte_count=4096,dependencies=(),emit=emit,
            hbm_pieces=lambda address,size:[(address,size)])

    def test_isolated_slots_and_existing_install_fences(self):
        cache=self.cache();self.read(cache,'f',0);self.read(cache,'e',0);self.read(cache,'e',1)
        self.read(cache,'e',2);before=len(self.events);self.read(cache,'f',0)
        self.assertEqual(len(self.events),before+1)  # consume only, fixed chunk retained
        self.assertEqual(self.events[-1]['target'],'HBM')
        receipt=cache.receipt();self.assertEqual(receipt['capacity_bytes'],16384)
        self.assertEqual(sum(p['capacity_bytes'] for p in receipt['partitions'].values()),16384)
        installs=[e for e in self.events if e['target']=='HBM' and e['op']=='W']
        expert_installs=[e for e in installs if e['addr']>=0x102000]
        self.assertTrue(expert_installs)
        self.assertTrue(all(0x102000<=e['addr']<0x104000 for e in expert_installs))
        # Third expert chunk reuses the first expert slot; install must wait
        # for the earlier consumer, not merely its own HBF/D2D fill.
        self.assertGreater(len(expert_installs[-1]['dependencies']),1)

    def test_batch_counters_reset_but_residency_survives(self):
        cache=self.cache();self.read(cache,'f',0);cache.begin_batch();self.read(cache,'f',0)
        self.assertEqual(cache.counters['hit_bytes'],4096)
        self.assertEqual(cache.counters['fill_bytes'],0)
        self.assertEqual(cache.receipt()['cumulative']['fill_bytes'],4096)

    def test_invalid_budgets_fail(self):
        for fixed in (0,1,16384,20480):
            with self.assertRaises(ValueError):self.cache(fixed)

    def test_descriptor_budget_uses_chunk_slots_not_payload_or_future_routes(self):
        model=SimpleNamespace(memory_objects=[SimpleNamespace(kind='expert_weight',bytes=900),
            SimpleNamespace(kind='embedding',bytes=32),SimpleNamespace(kind='lm_head',bytes=10),
            SimpleNamespace(kind='router_weight',bytes=1)],embedding_bytes=32,vocab_size=8)
        budget=descriptor_nonexpert_budget(model,8)
        self.assertEqual(budget['recurring_nonexpert_slots'],3)
        self.assertEqual(budget['maximum_embedding_row_slots'],1)
        self.assertEqual(budget['nonexpert_cache_bytes'],32)
        model.embedding_bytes=80;model.vocab_size=8
        self.assertEqual(descriptor_nonexpert_budget(model,8)['maximum_embedding_row_slots'],2)


class PartitionNativeTests(unittest.TestCase):
    def test_native_small_model_and_independent_partition_counters(self):
        from tests.python.moe.test_qwen_closed_loop import serving_fixture
        from tests.python.moe.test_qwen_routing import request_fixture
        from workloads.moe.qwen.adapter import build_model,build_traces
        from workloads.moe.qwen.routing import parse_routing
        from workloads.moe.qwen.closed_loop import artifact,run_scenario,write_json
        from reports.moe.qwen_cache_audit import inspect
        from reports.moe.qwen_cache_partition_compare import compare_pair
        from serveloop.run import default_run_config
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);raw=root/'raw.json';raw.write_text(json.dumps(request_fixture()))
            config,index,audit=serving_fixture();model=build_model(config,index,audit,layers=2)
            sample=parse_routing(raw,request_id='test_0',num_layers=2,num_experts=4,top_k=2)
            requests,router=build_traces(sample,model,decode_steps=2)
            run_config=default_run_config(timing='roofline',peak_tflops=989,efficiency=.6,prefetch_depth=0)
            run_config['scheduler'].update(max_batch_requests=1,max_batch_tokens=2,prefill_chunk_tokens=2)
            (root/'inputs').mkdir();write_json(root/'inputs/model.json',model.canonical())
            for filename,value in [('requests',requests.canonical()),('router',router.canonical()),
                                   ('run_config',run_config),('model_audit',audit)]:
                write_json(root/'inputs'/f'{filename}.json',value)
            workflow=dict(original_layers=2,simulated_layers=2,prefill_tokens=sample.prefill_tokens,
                decode_steps=2,activation_coverage='off',raw_source=artifact(raw),
                simulator=artifact(ROOT/'build/hbfsim'),
                system_configs=[artifact(ROOT/'configs/systems/server-hbm128-hbf512.cfg')],
                route_mode='real',seed=1,expert_issue='concurrent',issue_batch=None,
                physical_heatmap_bins=0,resource_events=False,resource_batch=None,
                scenarios=['weights-hbf-staged'])
            write_json(root/'workflow.json',workflow)
            result=run_scenario(output=root/'weights-hbf-staged',scenario='weights-hbf-staged',
                simulator=ROOT/'build/hbfsim',system_paths=[ROOT/'configs/systems/server-hbm128-hbf512.cfg'],
                model=model,requests=requests,router=router,run_config=run_config,
                cache_bytes=64*2**20,chunk_bytes=2**20,nonexpert_cache_bytes=8*2**20)
            self.assertEqual(result['serveloop']['result'],'pass')
            batches,roles=inspect(root)
            self.assertEqual(len(batches),3)
            self.assertTrue(roles)
            import shutil
            baseline=root/'baseline';baseline.mkdir()
            shutil.copytree(root/'inputs',baseline/'inputs')
            write_json(baseline/'workflow.json',workflow)
            run_scenario(output=baseline/'weights-hbf-staged',scenario='weights-hbf-staged',
                simulator=ROOT/'build/hbfsim',system_paths=[ROOT/'configs/systems/server-hbm128-hbf512.cfg'],
                model=model,requests=requests,router=router,run_config=run_config,
                cache_bytes=64*2**20,chunk_bytes=2**20)
            comparison,_,_=compare_pair((baseline,root,'synthetic','0',64*2**20))
            self.assertEqual(comparison[0]['requested_bytes'],comparison[1]['requested_bytes'])
            placement=root/'weights-hbf-staged/placement.json'
            before=placement.read_text();changed=json.loads(before);changed['hbm_model_cache_bytes']+=2**20
            placement.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,'capacity or static backing'):
                compare_pair((baseline,root,'synthetic','0',64*2**20))
            placement.write_text(before)
            path=root/'weights-hbf-staged/batches/0001/remap.json'
            original=json.loads(path.read_text());original['state_after']['weight_cache']['partitions']['expert']['batch_counters']['hit_bytes']=1
            path.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError,'partition independent'):inspect(root)


if __name__=='__main__':unittest.main()
