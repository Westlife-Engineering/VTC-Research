"""Inject verified, class-level E001 numbers into the portable local viewer."""
import argparse
import csv
import json
from pathlib import Path

TEMPLATE = Path(__file__).parent / 'results/explorer.html'
SOURCE_TAG = '<script id="data" type="application/json">'
SCOPES = ('a2', 'real', 'equal_class', 'equal_dataset')
SCORES = ('tiny_detected', 'tiny', 'true_positives', 'positive', 'false_positives', 'normal', 'image_auroc',
          'image_ap', 'pixel_ap', 'balanced_accuracy', 'threshold', 'cal_n', 'invalid')
METRICS = ('tiny_recall', 'fpr', 'recall', 'pixel_ap', 'image_ap', 'image_auroc', 'balanced_accuracy')


def number(s):
    if not s:
        return None
    f = float(s)
    return int(f) if f.is_integer() else f


def records(folder, key):
    with (folder/(key+'.csv')).open(encoding='utf-8') as f:
        yield from csv.DictReader(f)


def payload(folder):
    evidence = json.loads((folder/'evidence.json').read_text())
    out = dict(run=evidence['run_id'], selected=evidence['decisions'].get('lock', {}).get('selected'), stages={})
    clocks = {(r['stage'],r['scope'],r['mode'],r['arm']):r for r in records(folder,'timing')}
    for r in records(folder,'scores'):
        layer, cat, arm, stage = (r[k] for k in ('layer','category','arm','stage'))
        if (r['ref'], r['support'], r['status']) != ('M','ref','passed') or layer not in ('16','lang'):
            continue
        target = out['stages'].setdefault(stage, {}).setdefault(layer, dict(classes={}, pairs={}, changes={}))
        t = clocks.get((stage,cat,'vision' if layer == '16' else 'first',arm), {})
        generated = clocks.get((stage,cat,'generate',arm), {}) if layer == 'lang' else {}
        entry = {k: number(r.get(k)) for k in SCORES}
        entry.update({k:number(t.get(k)) for k in ('p50','p95','rows')})
        entry['generated'] = number(generated.get('p50'))
        target['classes'].setdefault(cat,{})[arm] = entry
    for key in ('paired', 'macro', 'changes'):
        if not (folder/(key+'.csv')).exists():
            continue
        for r in records(folder,key):
            stage = r['stage']
            layer, pair = r['pair'].split('/')
            if layer not in ('16','lang'):
                continue
            who = r.get('scope',r.get('category'))
            if who in SCOPES and ((stage == 'P2b' and who == 'equal_dataset') or
                                  (stage == 'P3' and who == 'equal_class')):
                continue
            target = out['stages'][stage][layer]
            if key == 'changes':
                if r['subset'] in ('all','tiny','normal','positive'):
                    tag = r['kind']+'_'+r['subset']
                    target['changes'].setdefault(pair,{}).setdefault(who,{})[tag] = [
                        int(r[k]) for k in ('wrong_to_right','right_to_wrong','changed_groups','groups')
                    ] + [number(r['zero_new_error_upper_95'])]
            elif r['metric'] in METRICS:
                target['pairs'].setdefault(pair,{}).setdefault(who,{})[r['metric']] = [
                    number(r[k]) for k in ('base','candidate','lo','hi','draws')]
    return out


def generate(folder, output):
    source = TEMPLATE.read_text(encoding='utf-8')
    head, tail = source.split(SOURCE_TAG)
    _, tail = tail.split('</script>',1)
    body = json.dumps(payload(folder), ensure_ascii=False, allow_nan=False, separators=(',',':'), sort_keys=True)
    result = head + SOURCE_TAG + body.replace('<',r'\u003c') + '</script>' + tail
    output.write_text(result,encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tables',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    generate(args.tables,args.output)
