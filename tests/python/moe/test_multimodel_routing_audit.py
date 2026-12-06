import sys
from pathlib import Path
import json
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from workloads.moe.analysis.routing_audit import architecture, audit


class AuditTests(unittest.TestCase):
    def test_llama_text_architecture_does_not_use_vision_layer_count(self):
        config={'model_type':'llama4','text_config':{'model_type':'llama4_text',
            'num_hidden_layers':48,'num_local_experts':128,'num_experts_per_tok':1,
            'interleave_moe_layer_step':2},'vision_config':{'num_hidden_layers':34}}
        shape=architecture(config)
        self.assertEqual(shape['physical_layers'],48)
        self.assertEqual(shape['experts'],128)
        self.assertEqual(shape['top_k'],1)
        self.assertEqual(shape['null_layer_ids'],list(range(0,48,2)))

    def test_null_identity_and_top1_are_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.json'
            p.write_text(json.dumps([{'0':None,'1':[[2],[1]]},{'0':None,'1':[[0]]}]))
            r=audit(p)
            self.assertEqual(r['routed_layer_ids'],[1]);self.assertEqual(r['null_layer_ids'],[0])
            self.assertEqual(r['observed_top_k'],1)
            p.write_text(json.dumps([{'0':None,'1':[[2]]},{'0':[[0]],'1':[[0]]}]))
            with self.assertRaisesRegex(ValueError,'null layer'):audit(p)

    def test_duplicate_expert_and_duplicate_json_key_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.json';p.write_text('[{"0":[[1,1]]},{"0":[[1,2]]}]')
            with self.assertRaises(ValueError):audit(p)
            p.write_text('[{"0":null,"0":[[1]]},{"0":[[1]]}]')
            with self.assertRaises(ValueError):audit(p)


if __name__=='__main__':unittest.main()
