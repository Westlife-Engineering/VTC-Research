import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bridge_results as bridge


def write(path, value):
    path.write_text(json.dumps(value),encoding='utf-8')


def zipped(path, rows):
    with gzip.open(path,'wt',encoding='utf-8') as target:
        for row in rows:
            print(json.dumps(row),file=target)


def sample():
    return dict(group_id='piece',view_id='view',visibility='visible',router_ids=['a','b'],support_view_ids=['a'],
                questions={f:dict(question_id=f'piece-{f}',letters=['A','B'],option_ids=dict(A='red',B='blue'),
                                  target=0,prompt=f'prompt-{f}') for f in bridge.FIELDS})


def paired_data(tmp):
    row = sample()
    candidates = dict(first_id=4,logits=[8.,7.],option_token_ids=[4,5],length=115,positions=bridge.sha('pos'))
    checkpoint_path = tmp/'checkpoint.pt'
    checkpoint_path.write_bytes(b'checkpoint fixture')
    record = dict(weights=bridge.sha('branch'),sha256=bridge.digest(checkpoint_path),step=384,path=str(checkpoint_path))
    checkpoint = dict(weights=record,seed=42)
    write(tmp/'fit.json',dict(steps=384,checkpoints=[record],adapter_out=bridge.sha('adapter')))
    arms = [dict(name=f'wide{k}',k=k,mode='wide',which='A',model=checkpoint) for k in bridge.BUDGETS]
    job = dict(split='dev1',support_seed=42,action='replay',arms=arms)
    done = dict(weights=bridge.sha('adapter'),historical_hash=bridge.sha('old'),historical_match=False,
                counts=dict(maps=4,b4=8,b3=6,b1=6,b1_flips=6,b3_flips=6))
    worker = dict(path=tmp,job=job,done=done)
    layouts = {}
    requests = []
    for arm in arms:
        k, name = arm['k'], arm['name']
        idx = list(range(k))
        layout = dict(input_sha256=bridge.sha('in-vis'),idx=idx,raw=bridge.sha('raw'),a_sha256=bridge.sha('a-z'),
                      llm_support_ids=['a'],router_support_ids=['a'])
        decisions = {}
        for field,q in row['questions'].items():
            decision = dict(candidates,field=field,input_sha256=bridge.sha(f'in-{field}'),kq=k,kr=[16],generated=1,target=0)
            if field != 'binding':
                decisions[field] = decision
            req = dict(arm=name,group_id='piece',field=field,qid=q['question_id'],input_sha=decision['input_sha256'],
                       pos_sha=decision['positions'],length=decision['length'],idx=idx,raw=layout['raw'],
                       b4=dict(first=5,logits=[7.,8.],margin=1.,target_margin=-1.))
            if field != 'binding':
                req['b3'] = dict(first=4,logits=[8.,7.],margin=1.,target_margin=1.,max_vocab_delta=1.)
                req['b1'] = dict(first=4,logits=[8.,7.],margin=1.,target_margin=1.,max_vocab_delta=1.)
            requests.append(req)
        layouts[name] = dict(spec=arm,rows={'piece':dict(layout=layout,decisions=decisions)})
    zipped(tmp/'bridge.jsonl.gz',requests)
    return row, worker, layouts, requests


class BridgeAuditTests(unittest.TestCase):
    def test_timing_manifest_extends_both_dev_and_warmup(self):
        ordinary=set(bridge.timing_files({'arms':[{'which':''},{'which':'AB'}]}))
        four=set(bridge.timing_files({'arms':[{'which':'A'},{'which':'ABCD'}]}))
        self.assertEqual(ordinary-set(bridge.DEV),{'train64.jsonl','train64-main.jsonl','train64-router.jsonl'})
        self.assertEqual(four-set(bridge.FOUR_DEV),ordinary-set(bridge.DEV)|{'train64-4shot-warmup.jsonl'})
        self.assertNotIn('dev1-main.jsonl',four)

    def test_cross_batch_flips_are_evidence_and_b3_must_match(self):
        with TemporaryDirectory() as tmp:
            row, worker, quality, requests = paired_data(Path(tmp))
            checks = bridge.Comparisons()
            replay, counts = bridge.audit_replay(worker,{'piece':row},quality,checks)
            self.assertEqual(checks.same_batch_mismatches,0)
            self.assertEqual(counts['binding_b4_only'],2)
            self.assertEqual(len(replay),8)
            summary = checks.compact()
            first = next(r for r in summary if r['comparison'] == 'replay B4 − replay B3')
            self.assertEqual(first['first_flip'],1)
            self.assertEqual(first['lost'],1)
            self.assertEqual(first['vocab_max_abs']['max_abs'],1.)
            quality['wide16']['rows']['piece']['decisions']['type']['logits'] = [8.5,7.]
            drift = bridge.Comparisons()
            bridge.audit_replay(worker,{'piece':row},quality,drift)
            self.assertEqual(drift.same_batch_mismatches,1)
            self.assertTrue(any(r['same_batch_mismatch'] for r in drift.details))
            requests[1]['input_sha'] = bridge.sha('different typed question input')
            zipped(worker['path']/'bridge.jsonl.gz',requests)
            with self.assertRaisesRegex(ValueError,'packed input drift'):
                bridge.audit_replay(worker,{'piece':row},quality,bridge.Comparisons())

    def test_timing_uses_same_question_and_recovers_missing_legacy_hash(self):
        with TemporaryDirectory() as tmp:
            row, worker, quality, _ = paired_data(Path(tmp))
            replay, _ = bridge.audit_replay(worker,{'piece':row},quality,bridge.Comparisons())
            match = quality['wide16']['rows']['piece']
            prompt = row['questions']['loc']
            before = match['decisions']['loc']
            current = dict(before,group_id='piece',view_id='view',visibility='visible',question_id=prompt['question_id'],
                           a_sha256=match['layout']['a_sha256'],router_support_ids=['a'],llm_support_ids=['a'],
                           idx=match['layout']['idx'],raw=match['layout']['raw'],option_order=['red','blue'],
                           pred='B',first_id=5,logits=[7.,8.],prompt_sha256=bridge.sha(prompt['prompt']),x=before['input_sha256'])
            del before['input_sha256']
            quality['wide16']['runtime'] = {}
            accepted = dict(rounds=[{'wide16':{0:current}}], label='timing',policy='resident',measured=False,hashes={})
            timing = dict(worker,job=dict(batch=1,panel=1),config={})
            with (patch('timing_results.read_worker',return_value=accepted),
                  patch.object(bridge,'resolved_arms',return_value=({'wide16':quality['wide16']['spec']},{'wide16':{}}))):
                checks = bridge.Comparisons()
                output = bridge.audit_timing(timing,{'piece':row},quality,replay,checks)
                self.assertEqual(output['packed_hash_verified'],1)
                self.assertEqual(checks.compact()[0]['first_flip'],1)
                output = bridge.audit_timing(timing,{'piece':row},quality,{},bridge.Comparisons())
                self.assertEqual(output['packed_hash_verified'],0)
                current['a_sha256'] = bridge.sha('different A')
                with self.assertRaisesRegex(ValueError,'slot or decision identity drift'):
                    bridge.audit_timing(timing,{'piece':row},quality,replay,bridge.Comparisons())

    def test_routing_recounts_indices_boundaries_and_checks_quality_digest(self):
        row = sample()
        scores = {m:bridge.sha(m) for m in ('wide','r2','r3')}
        neighbor = dict(group_id='piece',view_id='view',router_support_ids=['a','b'],**scores,
                        opportunities=2048,nearest_changes=40,empty_pairs=[4,4],center_wide=.15,center_rel=.17,relation=.4,
                        r3_mean_abs_weight_change=.1,r3_max_abs_weight_change=.2,r3_mean_score_change=.03,
                        r2_best_ref_switch=18,budgets={})
        quality = {}
        for k in bridge.BUDGETS:
            a = list(range(k))
            b = list(range(1,k+1))
            neighbor['budgets'][str(k)] = dict(idx=dict(wide=a,r2=b,r3=b,equal=a),intersection=k-1,
                 jaccard=(k-1)/(k+1),wide_boundary=sum(map(bridge.on_boundary,a)),r2_boundary=sum(map(bridge.on_boundary,b)),
                 first_nearest_change=10/(8*k),r3_vs_equal_exchanged=1,r2_larger_center=.08,r2_relation=.15)
            quality[f'wide{k}'] = dict(spec=dict(name=f'wide{k}',k=k,mode='wide',which='AB',model={}),
                         rows={'piece':dict(layout=dict(idx=a,router_support_ids=['a','b'],score_sha=scores['wide']))})
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            head = path/'r3.pt'
            head.write_bytes(b'fixed R3 checkpoint')
            worker = dict(path=path,job=dict(r3=dict(mode='r2',path=str(head),sha256=bridge.digest(head),weights='head')))
            zipped(path/'neighbors.jsonl.gz',[neighbor])
            report = bridge.check_neighbors(worker,{'piece':row},quality)
            self.assertEqual(report['all_grid']['nearest_opportunities'],2048)
            self.assertEqual(report['all_grid']['raster_pair_opportunities'],131072)
            self.assertEqual(report['top_k'][16]['selected_nearest_opportunities'],128)
            self.assertEqual(report['top_k'][64]['r3_vs_equal_exchanged'],1)
            self.assertEqual(report['quality_matches']['wide16']['score_digests'],1)
            quality['wide16']['rows']['piece']['layout']['score_sha'] = bridge.sha('drift')
            with self.assertRaisesRegex(ValueError,'score digest differs'):
                bridge.check_neighbors(worker,{'piece':row},quality)
