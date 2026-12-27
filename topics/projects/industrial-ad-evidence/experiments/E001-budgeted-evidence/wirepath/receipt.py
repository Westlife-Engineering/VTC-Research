"""OI01. Check artifact receipts for the interrupted parent. Never ingest its responses."""
import json
from common import ROOT,sha,parent_file

def compare(new,old):
    d=ROOT/'runs'/old
    reg=json.loads((d/'run.json').read_bytes())
    assert reg['status']=='incomplete' and reg['run_id']==old and reg['tag']=='OI01-read7'
    assert reg['acceptance']['exit_code'] is None
    raw=(d/'artifacts.json').read_bytes()
    assert any(x['uri']==str(d/'artifacts.json') and x['sha256']==sha(raw) for x in reg['evidence'])
    old_receipts=json.loads(raw)
    src=(d/'source.json').read_bytes()
    assert old_receipts['source.json']['sha256']==sha(src)
    orig=json.loads(src)
    retry=json.loads(parent_file(new,'source.json').read_bytes())
    for name in ('wirepath/read.py','wirepath/design.py','engine.py','multitask/vqa.py','fruitqa/read.py'):
        assert orig[name]==retry[name]
    return {name:sha(parent_file(new,name).read_bytes())==old_receipts[name]['sha256']
            for name in ('read.jsonl','blind.json')}
