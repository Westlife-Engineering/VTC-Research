import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import timing_results as results


def write(root, name, body):
    (root/name).write_text(json.dumps(body), encoding='utf-8')


def write_lines(path, rows):
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')


SPECS = [dict(name='wide', mode='wide', which='A', k=16, head=None, position='p0'),
         dict(name='rel', mode='r2', which='AB', k=16, head=None, position='p0')]


def mock_round(round_id, measured):
    n = 16 if round_id == -1 else 192
    states = ('normal', 'visible', 'invisible', 'visible')
    running = 100_000_000
    for i in range(n):
        state = states[i%4]
        f = (i//4 if state != 'visible' else i//2)%3
        arm_order = (i+round_id+1)%len(SPECS)
        for j, arm in enumerate(SPECS[arm_order:]+SPECS[:arm_order]):
            name = arm['name']
            rel = name == 'rel'
            ms = (1 + rel + round_id + i/200) if round_id >= 0 else 1.0
            key = f'{"train" if round_id == -1 else "dev"}-{i}'
            row = dict(arm=name, round=round_id, i=i, order=j, question_id=f'{key}-{f}', group_id=key,
                       view_id=key+'-image', field=results.FIELDS[f], visibility=state,
                       llm_support_ids=['a'], router_support_ids=['a','b'] if rel else ['a'], a_sha256='a-sha',
                       first_id=88, pred='A', answer='red', logits=[-.2,-.7], length=56, kq=16, kr=[16],
                       generated=1, target=0, option_order=['red','blue'], option_token_ids=[88,89],
                       prompt_sha256='prompt-sha', idx=list(range(16)), x='input-sha', raw='raw-sha',
                       positions='positions-sha', breakdown=None, base=10, mem=dict(peak=18,allocated=16,reserved=24),
                       ms=ms, t0=running, reference_bytes=dict(a=2,blocks=8 if rel else 4,
                                                              relations=2 if rel else 0,mask=2 if rel else 0,
                                                              total=14 if rel else 6))
            if measured:
                host = dict.fromkeys(results.MODULES, 0.)
                stream = dict.fromkeys(results.MODULES, 0.)
                host['vision'], stream['vision'] = ms-.2, ms-.4
                row['breakdown'] = dict(host_ms=host, stream_ms=stream, fence_ms=.1, lead_ms=.1,
                                        span_ms=ms-.4, event_start_ns=running+100_000)
            running += round(ms*1e6)+100
            yield row


def attempt(root, policy='resident', measured=False):
    root.mkdir()
    worker = root/'worker-0'
    worker.mkdir()
    config = dict(run_id=root.name, attempt=1, e001='parent', manifests={'dev1.jsonl':'sha'})
    write(root,'config.json',config)
    write(root,'dispatch.json',dict(passed=True))
    write(worker,'dispatch.json',dict(accepted=True,rc=0))
    job = dict(module='timing',policy=policy,stages=measured,arms=SPECS)
    write(worker,'resolved.json',dict(uuid='card',job=job,parent_config=results.digest(root/'config.json')))
    repeats = 3 if policy == 'resident' and not measured else 1
    device = dict(uuid='card',name='RTX 3090',pids=[123])
    write(worker,'host.json',dict(device=device,qwen='model',torch='2.4',cuda='12',bf16=True,
                                  attention='SDPA',side=448,taps=[16]))
    write(worker,'done.json',dict(policy=policy,stages=measured,repeats=repeats,cache_hits=0,cache_writes=0,
                                  arms=2,warmup=32,requests=repeats*384,device_end=device))
    if policy != 'cold':
        write(worker,'bank.json',dict(policy=policy,storage='cpu' if policy == 'upload' else 'cuda:0',
                                      count=2,a_count=1,wall_s=1.,bytes=14,mem=dict(peak=25),references=[
                                          dict(view='a',cache=dict(blocks=4,relations=1,mask=1),a_bytes=2,bytes=8),
                                          dict(view='b',cache=dict(blocks=4,relations=1,mask=1),a_bytes=0,bytes=6)]))
    write(worker,'arms.json',SPECS)
    write_lines(worker/'warmup.jsonl',mock_round(-1, measured))
    write_lines(worker/'requests.jsonl',(r for i in range(repeats) for r in mock_round(i, measured)))
    return root, worker/'requests.jsonl'


class TimingResultsTest(unittest.TestCase):
    def test_same_physical_device(self):
        with self.assertRaisesRegex(ValueError,'UUID'):
            results.compare_runs([dict(device=dict(uuid='a')),dict(device=dict(uuid='b'))])


    def test_round_deltas_modules_bank_and_cross_policy_quality(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            resident, _ = attempt(root/'resident')
            upload, _ = attempt(root/'upload','upload')
            separate, _ = attempt(root/'stages',measured=True)
            cold, _ = attempt(root/'cold','cold')
            report = results.summarize(results.load([resident,upload,separate,cold]))
        main, transferred, observed, unbuilt = report['timing_workers']
        self.assertEqual(len(main['timing']), 6)
        self.assertEqual(main['quality'][0]['exact_repeat_requests'], 384)
        self.assertAlmostEqual(main['paired'][0]['delta_ms']['p50'], 1.)
        self.assertAlmostEqual(main['paired'][0]['delta_ms']['p95'], 1.)
        self.assertEqual(main['timing'][0]['peak_extra_bytes'], 8)
        self.assertEqual(main['timing'][1]['reference_bytes']['total'], 14)
        self.assertEqual(main['bank']['bytes']['relations'], 2)
        self.assertEqual(transferred['bank']['storage'], 'cpu')
        self.assertIsNone(unbuilt['bank'])
        self.assertEqual(observed['modules'][0]['module'], 'preprocess')
        self.assertEqual(len(observed['modules']), 2*(len(results.MODULES)+2))
        self.assertEqual([c['exact_outputs'] for c in report['cross_run_checks']], [384]*6)
        self.assertIn('Paired P50 / P95 ms', results.markdown(report))

    def test_rejects_repeated_output_drift_and_unaccepted_attempt(self):
        with TemporaryDirectory() as tmp:
            root, path = attempt(Path(tmp)/'resident')
            rows = results.lines(path)
            rows[-1]['logits'][1] -= 1.
            write_lines(path, rows)
            with self.assertRaisesRegex(ValueError, 'round replay'):
                results.load([root])
            write(root,'dispatch.json',dict(passed=False))
            with self.assertRaisesRegex(ValueError, 'dispatch failed'):
                results.load([root])

    def test_rejects_cross_policy_position_drift(self):
        with TemporaryDirectory() as tmp:
            resident, _ = attempt(Path(tmp)/'resident')
            upload, path = attempt(Path(tmp)/'upload','upload')
            rows = results.lines(path)
            rows[-1]['positions'] = 'other'
            write_lines(path, rows)
            with self.assertRaisesRegex(ValueError, 'cross-run quality or input drift'):
                results.summarize(results.load([resident,upload]))
