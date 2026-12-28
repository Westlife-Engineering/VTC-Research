"""Offline validation of the published timing tables and figure. Python standard library only."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import unittest

from lt.request_plot import figure


EXP = Path(__file__).resolve().parents[1]
DIR = EXP/'results'/'timing'


def read(name):
    with (DIR/(name+'.csv')).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


class Portable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = json.loads((EXP/'configs'/'timing-requests.json').read_bytes())['groups']
        cls.rows = read('arms')
        cls.arms = {(r['group'],r['arm']): r for r in cls.rows}

    def close(self, a, b):
        self.assertTrue(math.isclose(float(a),float(b),abs_tol=2e-7,rel_tol=1e-8),(a,b))

    def test_runs_and_panel(self):
        jobs = read('jobs')
        self.assertEqual(Counter(j['group'] for j in jobs if j['status']=='passed'),
                         Counter([*self.groups,'T4','T5']))
        self.assertEqual(len({j['run'] for j in jobs}),len(jobs))
        self.assertEqual(len(self.rows),len(self.arms))
        self.assertEqual(len({j['uuid'] for j in jobs if j['status']=='passed'}),1)
        for j in jobs:
            g = j['group']
            rec = json.loads((EXP/'results'/'runs'/(j['run']+'.json')).read_bytes())
            self.assertEqual((rec['label'],rec['status'],rec['evidence'][0]['sha256']),
                             (g,j['status'],j['evidence']))
            self.assertEqual(rec['hardware']['uuid'] or '',j['uuid'])
            self.assertEqual(str(rec['hardware']['gpu'] or ''),j['gpu'])
            self.assertTrue(rec['artifact_uri'].startswith('lt://runs/'))
            self.close(rec['gpu_hours'],j['gpu_hours'])
            self.assertTrue(0<=float(j['seconds'])<1800)
            if j['suite']=='preflight':
                self.assertEqual((j['measured'],j['status'],j['uuid']),('0','incomplete',''))
            arms = [a for key,a in self.arms if key==g]
            if j['status']!='passed':
                self.assertEqual(j['measured'],'0')
                continue
            if j['suite'] in ('pilot','bank_build'):
                self.assertEqual(arms,[])
                continue
            if g in self.groups:
                self.assertEqual(self.groups[g]['arms'],arms)
            self.assertEqual((int(j['measured']),int(j['warm']),int(j['checked'])),
                             (576*len(arms),16*len(arms),38))

    def test_totals_and_rates(self):
        for x in self.rows:
            self.assertEqual((int(x['n']),int(x['requests'])),(192,576))
            for k in ('n','correct'):
                self.assertEqual(sum(int(x[f+'_'+k]) for f in ('vis','loc','type','binding')),int(x[k]))
            if x['group'] in ('T4','T5'):
                continue
            self.assertEqual(sum(int(x[k]) for k in ('limit','eos','fixed')),576)
            self.assertEqual(int(x['output_ids']),int(x['decode_ids'])+576)
            self.close(576/float(x['e2e_total_s']),x['requests_per_s'])
            self.close(float(x['tpot_ms'])*float(x['decode_ids_per_s']),1000)
            self.assertTrue(int(x['baseline_bytes'])<=int(x['peak_bytes'])<=int(x['peak_reserved']))
            self.assertEqual(sum(int(x[k+'_correct']) for k in ('normal','visible','invisible')),int(x['correct']))
            for p in ('p50','p95'):
                first,last,text = [float(x[k+'_'+p+'_ms']) for k in ('ttft','last','e2e')]
                self.assertTrue(0<first<=last<=text)
            if x['suite']=='fixed8':
                self.assertEqual((x['fixed'],x['output_ids'],x['text_correct']),('576','4608',''))

    def test_paired_contrasts(self):
        observed = set()
        for r in read('pairs'):
            g,b,a = r['group'],r['reference'],r['arm']
            metric,p = r['metric'],r['percentile']
            key = (g,b,a,metric,p)
            self.assertNotIn(key,observed)
            observed.add(key)
            x,y = self.arms[g,b],self.arms[g,a]
            first,second = [float(v[f'{metric}_{p}_ms']) for v in (x,y)]
            self.close(second,r['ms'])
            self.close(second-first,r['delta_ms'])
            self.close(first/second,r['speedup'])
            if g!='T5':
                self.close(first,r['reference_ms'])
                net = int(y['correct'])-int(x['correct'])
                self.assertEqual(net,int(r['first_rescued'])-int(r['first_lost']))
                if metric=='e2e' and p=='p50':
                    self.assertEqual(net,int(r['net_correct']))
        expected = {(g,b,a,m,p) for g,c in self.groups.items() if c['suite'] in ('wall','fixed8','file')
                    for b,a in combinations(c['arms'],2) for m in ('ttft','last','e2e') for p in ('p50','p95')}
        self.assertEqual({key for key in observed if key[0]!='T5'},expected)
        self.assertEqual(len(observed)-len(expected),18)

    def test_stage_conservation(self):
        compared = defaultdict(dict)
        for r in read('stages'):
            key = r['group'],r['reference'],r['arm']
            stage = r['stage']
            self.assertNotIn(stage,compared[key])
            delta = float(r['delta_ms'])
            self.close(float(r['mean_ms'])-float(r['reference_mean_ms']),delta)
            compared[key][stage] = delta
        for (g,b,a),phases in compared.items():
            if g=='T4':
                continue
            self.close(phases['elapsed'],float(self.arms[g,a]['e2e_mean_ms'])-float(self.arms[g,b]['e2e_mean_ms']))
            if self.groups[g]['suite']=='overlap':
                self.close(sum(phases['transport.'+k] for k in ('before_blocks','in_blocks','after_blocks')),
                           phases['transport.copy_span'])
                continue
            for clock in ('stream','host'):
                fields = ('query','reference','route_pack','first_lm','decode_text','residual')
                self.close(sum(phases[clock+'.'+k] for k in fields),phases['elapsed'])

    def test_controlled_length_and_failed_attempt(self):
        jobs = read('jobs')
        pilot, = [x for x in jobs if x['group']=='T12p' and x['status']=='passed']
        formal, = [x for x in jobs if x['group']=='T12' and x['status']=='passed']
        self.assertEqual(int(pilot['natural_prefix_matches']),30)
        self.assertEqual(int(pilot['kv_exact']),30)
        self.assertEqual(int(pilot['natural_steps'])+int(pilot['forced_steps']),240)
        self.assertTrue(0<int(pilot['post_eos_drift'])<=int(pilot['forced_steps']))
        self.assertEqual(int(formal['natural_prefix_matches']),1776)
        self.assertEqual(int(formal['full_pilot_matches']),30)
        failed, = [x for x in jobs if x['group']=='T12p' and x['status']=='failed']
        self.assertEqual((failed['measured'],failed['matched_with_retry']),('0','12'))
        for name in self.groups['T12']['arms']:
            for field in ('n','correct','invalid','input_length_mean','kq','kr','parameters','model'):
                self.assertEqual(self.arms['T6',name][field],self.arms['T12',name][field])

    def test_reference_storage_and_clocks(self):
        for g in ('T10','T17','T20','T21','T24'):
            for name in self.groups[g]['arms']:
                x = self.arms[g,name]
                low,high = (int(x['transfer_bytes_'+k]) for k in ('min','max'))
                expected = 0
                if g=='T10':
                    if name.endswith(('.prefetch','.upload')):
                        expected = 17*(1<<18)
                elif g!='T24':
                    expected = (666 if 'P61' in name else 261)*(1<<20)
                self.assertEqual(low,expected)
                self.assertEqual(high,expected+(4608 if 'P61' in name and expected else 0))
        for name in self.groups['T21']['arms']:
            x = self.arms['T21',name]
            early = name.endswith('.ahead')
            self.assertEqual(int(x['copy_ends_before_blocks']),576 if early else 0)
            self.assertEqual(int(x['copy_within_blocks']),0 if early else 576)
            self.assertEqual(float(x['copy_min_lead_ms'])>0,early)
        for name in self.groups['T22']['arms']:
            x = self.arms['T22',name]
            self.assertLess(float(x['file_p50_ms']),float(x['ttft_p50_ms']))
            self.assertEqual(int(x['bare_letters'])+int(x['with_period']),192)
            self.assertEqual(int(x['output_ids']),3*(384+int(x['with_period'])))
            self.close(float(x['e2e_mean_ms'])-float(x['last_mean_ms']),x['detokenize_mean_ms'])
            self.close(float(x['decode_ms'])/int(x['decode_ids']),x['tpot_ms'])

    def test_figure(self):
        sha = sha256((DIR/'arms.csv').read_bytes()).hexdigest()
        self.assertEqual((DIR/'overview.svg').read_text(encoding='utf-8'),figure(self.rows,sha))


if __name__=='__main__':
    unittest.main()
