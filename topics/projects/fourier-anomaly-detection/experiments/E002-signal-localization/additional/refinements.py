"""Publish additional diagnostic checks separately from the locked scores and operators."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import tempfile

import pandas as pd
from signalops.provenance import ROOT,HERE,new_id,sha,checked,read,write,t0,elapsed,digest
from signalops.publish import output,FORBIDDEN
from expansion.interpret import read_csv
from .export import verified

FOLDERS = dict(dispersion='readout-check',regrid='grid-loss')


def supplement(study):
    start = t0()
    base = ROOT/'stages'/study
    tables = base/'tables'
    locked = read(base/'lock.json')
    fp = locked['hash']
    assert fp==digest(locked['protocol']) and not (ROOT/'stages/P3').exists()
    q = read(base/'quality-accepted.json')
    assert q['status']=='passed' and q['protocol']==fp
    inputs = [base/'lock.json',base/'quality-accepted.json',base/'scored/score.json',tables/'metrics.json']
    assert verified(tables/'metrics.json',fp)['input']==sha(inputs[2])
    verified(inputs[2],fp)
    name = FOLDERS[study]
    sources = [HERE/'additional/refinements.py']
    if study=='dispersion':
        from .lightcheck import report
        sources += [HERE/'additional/lightcheck.py',HERE/'additional/tests/test_lightcheck.py']
        images = pd.read_pickle(base/'scored/images.pkl')
        lights = read_csv(tables/'rank_lights.csv')
        gates = read_csv(tables/'gates.csv')
        tables_out = report(images,lights,gates)
        assert list(tables_out)==['gates_corrected','lights_verified','composition']
        corrected = tables_out['gates_corrected']
        difference = gates.compare(corrected)
        assert difference.index.size==1 and list(difference.columns.levels[0])==['rank_reversals']
        assert (gates[gates.method.eq('PhiD')].equals(corrected[corrected.method.eq('PhiD')]))
        assert list(map(len,tables_out.values()))==[48,1008,84]
        for frame in (tables_out['composition'],tables_out['lights_verified']):
            assert frame.loc[frame.status.ne('descriptive'),['standard_delta','other_delta']].isna().all().all()
    else:
        from .gridloss import diagnose
        sources += [HERE/'additional/gridloss.py',HERE/'additional/tests/test_gridloss.py',HERE/'additional/GRIDLOSS.md']
        inputs += [base/'imported.json',base/'quality-sealed.json',ROOT/'meta/anonymous-rgb.json']
        assert sha(inputs[-1])==locked['protocol']['anonymous_rgb']
        tables_out = diagnose()
    audit = ROOT/'audits'/name/new_id()
    audit.mkdir(parents=True)
    export = HERE/'results'/name
    with tempfile.TemporaryDirectory(dir=export.parent,prefix='.checks-') as tmp:
        out = Path(tmp)/name
        out.mkdir()
        counts = {}
        for key,data in tables_out.items():
            assert len(data)>0 and not set(data.columns)&FORBIDDEN
            assert key.replace('_','').isalnum()
            raw = audit/(key+'.csv')
            data.to_csv(raw,index=False)
            counts[key] = dict(rows=len(data),columns=len(data.columns),raw_sha256=sha(raw))
            output(data,out/(key+('.csv' if len(data)<=100 else '.csv.gz')))
            print(name,key,counts[key],flush=True)
        manifest = {p.name:sha(p) for p in sorted(out.iterdir())}
        record = dict(run=ROOT.name,study=study,diagnostic=name,protocol=fp,
              receipts={str(p.relative_to(ROOT)):sha(p) for p in inputs},
              code={str(p.relative_to(HERE)):sha(p) for p in sources},published=manifest,counts=counts)
        write(out/'evidence.json',record)
        if export.exists():
            assert {p.name for p in export.iterdir()}==set(manifest)|{'evidence.json'}
            for f in out.iterdir():
                checked(export/f.name,sha(f))
        else:
            out.rename(export)
    write(audit/'receipt.json',dict(**record,status='passed',cmd=sys.argv,export=sha(export/'evidence.json'),
                                    execution=elapsed(start)))
    print('additional audit',audit,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('study',choices=tuple(FOLDERS))
    supplement(parser.parse_args().study)
