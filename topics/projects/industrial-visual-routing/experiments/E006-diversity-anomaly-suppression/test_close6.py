"""Resource attribution and immutable audit tests. No CUDA, raw images or external data needed."""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import analysis6
from common6 import ALL, DIRECT
import ledger6
import provenance6
import summaries6


class AttributionTest(unittest.TestCase):
    def test_matrix_has_one_row_per_arm_and_preserves_population(self):
        rows=[dict(dataset=d,arm=a,micro='8',normal='35',positive='10',micro_tp='3',fp='1',tp='5',
                   auroc='0.73',ap='0.65',test_gate='') for d in summaries6.DS for a in ALL]
        raw=summaries6.markdown(rows).decode()
        self.assertEqual(raw.count('**代表**'),11)
        self.assertEqual(raw.count('3 / 1 / 5'),64*3)
        self.assertEqual(raw.count('73.00 / 65.00'),64*3)
        self.assertTrue(all(raw.count('| `'+a+'` |')==1 for a in ALL))
        with self.assertRaises(ValueError):
            summaries6.markdown(rows[:-1])
        with self.assertRaises(ValueError):
            summaries6.markdown(rows+rows[:1])
        rows[0]['normal']='34'
        with self.assertRaises(ValueError):
            summaries6.markdown(rows)

    def test_product_references_are_cached(self):
        banks={'regular':[None]*32,'small':[None]*12}
        with patch.object(analysis6,'cohort',return_value=(banks,[])):
            costs=analysis6.operational_cost('MVTec')
        self.assertEqual(set(costs),set(ALL))
        for arm,v in costs.items():
            if arm in ('D','V','ADORE_RANK','ADORE_SINGLE'):
                ref=(0,0,0)
            elif arm=='SETS_VLM':
                ref=(2,1,1)
            else:
                ref=(44,12,32)
            self.assertEqual(ref,(v['dataset_reference_images'],v['product_reference_min'],v['product_reference_max']))
            self.assertEqual(v['cached_reference_reencodes_per_query'],0)
            self.assertEqual(v['qwen_forward'],arm not in DIRECT)
            if arm in DIRECT:
                self.assertIsNone(v['entry_rows'])
                self.assertIsNone(v['prefill_kv_bytes'])
            else:
                self.assertEqual(v['entry_rows'],576 if arm=='D' else 192)
                self.assertEqual(v['prefill_kv_bytes'],(613 if arm=='D' else 229)*57344)
        self.assertEqual(costs['AP192']['tapped_block'],16)
        self.assertEqual(costs['A2_block_32']['tapped_block'],32)
        self.assertEqual(costs['PC_MAP_5']['expert_pixels'],224**2)
        self.assertEqual(costs['DINO192']['full_visual_passes'],2)

    def test_exclusive_memory_attribution(self):
        with TemporaryDirectory() as tmp:
            log=Path(tmp)/'sample'
            instant=datetime(2026,12,17,0,0,0,tzinfo=timezone.utc)
            log.write_text('\n'.join([instant.isoformat(),'0, GPU-X, 24000, 100',
                                      'GPU-X, 99, 500','GPU-Y, 12, 16000','GPU-X, 12, 22550']))
            start=instant.timestamp()
            w=dict(uuid='GPU-X',pid=12,slot='g3',start=start-7,end=start+3)
            other=dict(w,slot='old',start=start-64,end=start-10)
            samples,conflicts=ledger6.gpu_observations(log,[w,other])
            self.assertEqual(samples['g3'],[22550])
            self.assertEqual(conflicts['g3'],1)
            self.assertNotIn('old',samples)
            self.assertNotIn('old',conflicts)

    def test_session_includes_preload_and_teardown(self):
        slot=dict(slot='lane',start=1.,end=80.)
        tasks=[dict(key='a',attempt='/x/attempt-001'),dict(key='b',attempt='/y/attempt-002')]
        when={('lane','a','attempt-001'):4.,('lane','b','attempt-002'):71.}
        chunks=ledger6.split_slot(slot,tasks,when)
        self.assertEqual([(l,r) for _,l,r in chunks],[(1.,71.),(71.,80.)])
        with self.assertRaises(ValueError):
            ledger6.split_slot(slot,tasks[::-1],when)

    def test_dispatch_observation_uses_matching_device_and_client(self):
        w=dict(slot='g6-1',start=20.,end=42.,rc=0,physical=6,uuid='GPU-X',pid=313)
        records=dict(launch=[dict(slot='g6-1',gpu=6,pid=313,uuid='GPU-X',time=21.)],
                     release=[dict(slot='g6-1',gpu=6,rc=0,time=42.2)],
                     process_change=[dict(gpu=6,time=6.,pids=[10]),dict(gpu=6,time=19.5,pids=[]),
                                     dict(gpu=7,time=19.8,pids=[]),dict(gpu=6,time=22.,pids=[313])])
        ledger6.dispatch_evidence([w],records)
        self.assertEqual(w['observed_no_clients_to_launch_s'],1.5)
        with self.assertRaises(ValueError):
            ledger6.dispatch_evidence([dict(w,pid=316)],records)

    def test_missing_snapshot_is_not_recreated_on_verify(self):
        with TemporaryDirectory() as tmp, patch.object(analysis6,'R',Path(tmp)):
            with self.assertRaises(ValueError):
                analysis6.source_snapshot(['analysis6.py'],verify=True)
            self.assertFalse((Path(tmp)/'code').exists())
            snap=analysis6.source_snapshot(['analysis6.py'])
            self.assertEqual(analysis6.source_snapshot(['analysis6.py'],verify=True),snap)
            target=Path(snap['path'])/'analysis6.py'
            target.unlink()
            with self.assertRaises(ValueError):
                analysis6.source_snapshot(['analysis6.py'],verify=True)
            self.assertFalse(target.exists())

    def test_inventory_and_partition_scope(self):
        tags=provenance6.tags()
        self.assertEqual(len(tags),len(set(tags)))
        self.assertEqual(sum(t.startswith('analysis-') for t in tags),3)
        self.assertEqual(len(provenance6.GPU),16)
        self.assertEqual(len(provenance6.CANCELED),2)
        self.assertEqual(len(analysis6.CONTROLS),13)

    def test_csv_rejects_nonfinite_or_replaced_values(self):
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/'costs.csv'
            rows=[dict(a=1,missing=None)]
            result=analysis6.checked_csv(f,rows)
            self.assertEqual(analysis6.checked_csv(f,rows,True),result)
            with self.assertRaises(ValueError):
                analysis6.checked_csv(f,[dict(a=2)],True)
            with self.assertRaises(ValueError):
                analysis6.tabulate([dict(a=float('nan'))])


if __name__=='__main__':
    unittest.main()
