"""Publish summaries for the suppression, low-risk, and signed-width factorials."""
from argparse import ArgumentParser
import csv
import os
from pathlib import Path
import numpy as np
from common6 import digest,hashfile,require
import paired_panels as pp
import action_inventory as inventory
import action_statics as static

CROSSINGS=dict(P48=('suppression_mixture','sm'),P49=('low_crossing','lc'),P50=('tail_width','tw'))


def install():
    inventory.CONFIG.update(CROSSINGS)
    static.STAGES.update(CROSSINGS)


class Expanded(inventory.Study):
    def __init__(self,stage):
        install()
        super().__init__(stage)
        self.masks=self.u.mask_labels()
        self.sources['expanded']=hashfile(Path(__file__))
        if stage=='P48':
            self.sources['adapter']=hashfile(self.u.HERE/'sm_resume.py')

    def scope(self):
        p=self.pop
        # Primary summaries always separate deployable paths from split interventions.
        line=self.u.LINES
        groups={'deployable':tuple(line)}
        if self.stage=='P49':
            groups={'deployable':self.u.DEPLOYABLE_LINES,'diagnostic':self.u.DIAGNOSTIC_LINES}
        for label,lines in groups.items():
            allowed=np.isin(p.line,lines)
            native=self.raw[:,:,lines]
            assert native.shape[:3]==(len(self.u.RISK),self.w,len(lines))
            for split,keys,signal in (
                ('all',['all'],None),('risk',self.u.RISK,self.risk),('mask',list(range(self.w)),self.mask)):
                if signal is not None:
                    members={k:idx for k,idx in pp.groups(signal)}
                for j,key in enumerate(keys):
                    if signal is None:
                        sample=p.pos
                        source=native
                    else:
                        sample=members.get(j,p.pos[:0])
                        source=native[j] if split=='risk' else native[:,j]
                    ids=sample[allowed[sample]]
                    total=source.reshape(-1,len(self.u.FIELDS)).sum(0,dtype=np.int64)
                    require(total[-3]==len(ids),'overall scope alignment')
                    yield dict(scope=label,group=split,label=key,
                        states=int(source.size//len(self.u.FIELDS)*self.s),
                        **dict(zip(self.u.FIELDS,map(int,total))),**self.summary(ids))

    def export(self,verify):
        p,u=self.pop,self.u
        def table(k,rows,part=2600):
            self.public(k,rows,verify,part)
        for file in sorted(u.OUT.glob('*.csv')):
            with file.open()as fp:
                table(file.stem,csv.DictReader(fp))
            require(self.files[file.stem]['sha256']==hashfile(file),'source inventory')
        table('scopes',self.scope())
        # For P49 all forms of aggregates including the diagnostic lines carry a separate label.
        table('actions',(row for row in self.panels() if row['group'] in ('line','L','U','B')
                         and (self.stage!='P49' or row['group']=='line')))
        table('slices',self.histogram())
        table('matched',self.line_changes())
        table('spans',self.spans())
        kind=np.ones(self.n,bool) if self.stage!='P49' else np.isin(p.line,u.DEPLOYABLE_LINES)
        for main,role in [(True,'deployable'),(False,'diagnostic')]:
            ids=p.pos[kind==main]
            if not len(ids):
                continue
            def floors():
                first=np.unique(p.shared[ids],return_index=True)[1]
                for sample,z in [('all',ids),('distinct',ids[first])]:
                    for k,w in p.minima.items():
                        for v in pp.FLOORS:
                            q=z[w[z]>v]
                            yield dict(sample=sample,rule=k,floor=v,positions=len(z),strict=len(q),
                                       strong=int(p.strong[q].sum()))
            table('floors_'+role,floors())
            table('facets_'+role,p.facets(ids))
            wins=ids[p.weak[ids]>1000]
            table('over_half_'+role,(
                   dict(position=int(i),score_code=int(p.shared[i]),**self.name(i),
                        state=int(p.state[i]),drop_fp=int(p.fp[i]),drop_both=int(p.strong[i]),
                        minimum=int(p.weak[i]),**dict(zip(pp.DS,map(int,p.rates[i]))))for i in wins),4000)
            chosen={p.best(ids)}
            for v in (p.line,self.risk,self.mask):
                for _,part in pp.groups(v[ids]):
                    chosen.add(p.best(ids[part]))
            table('representatives_'+role,(self.record(i)for i in sorted(chosen)))
        report=dict(stage=self.stage,states=u.TOTAL,all_counts=self.total,sources=self.sources,
                    deployable=p.summary(p.pos[kind]),diagnostic=p.summary(p.pos[~kind]),tables=self.files)
        self.ix.draw.fixed(u.ROOT/'action_summary.json',dict(report=report,stamp=digest(report)),verify)
        print('accepted',self.stage,verify,digest(report),report['deployable'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=tuple(CROSSINGS))
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--common',choices=pp.DS)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==''and 1<=args.workers<=8,'CPU only')
    install()
    if args.common:static.run(args.stage,args.common,args.verify,args.workers)
    else:Expanded(args.stage).export(args.verify)
