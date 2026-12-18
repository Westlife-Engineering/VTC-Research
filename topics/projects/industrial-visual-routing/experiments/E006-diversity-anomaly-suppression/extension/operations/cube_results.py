"""Compare full action trees with nested candidate pools on exactly the same gates."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from importlib import import_module
from pathlib import Path
import os,sys

import numpy as np
from common6 import hashfile, load, require, digest
import paired_panels as pp

HERE=Path(__file__).resolve().parent
STAGES={'P40':('full_cube','fc'),'P42':('mixture_cube','mc')}
METRIC=('micro','fp','tp','inclusive_micro','inclusive_fp','strict_micro','strict_fp',
        'AUROC','AP','micro05','rounded_AUROC','rounded_AP','rounded_micro05')
ROLES=('L','U','B')


class Pools:
    """Lookup membership of every triple. Distances are to the historical eight-action grid."""
    def __init__(self,scan):
        self.a=a=scan.WIDTH
        self.all=a**3
        old=scan.PREVIOUS.astype(int)
        self.old=old
        self.winners=old[[2,6]]
        self.expanded=scan.LEGACY.astype(int)
        self.small=set(map(int,scan.positions(self.winners)))
        self.prev=set(map(int,scan.positions(old)))
        self.large=set(map(int,scan.positions(self.expanded)))
        self.spec=np.zeros((a,a,a),np.uint32)
        x,y,z=np.ogrid[:a,:a,:a]
        self.names=[]
        self.totals={}
        self.track('all',True)
        self.track_ids('two',self.small)
        self.track_ids('P34_8',self.prev)
        self.track_ids('P31_540',self.large)
        self.track('P26_only',(x<225)&(y<225)&(z<225))
        self.track('P17_any',((225<=x)&(x<281)) | ((225<=y)&(y<281)) | ((225<=z)&(z<281)))
        self.track('P19_any',(x>=281)|(y>=281)|(z>=281))
        self.track('one_action',(x==y)&(y==z))
        self.track('two_actions',((x==y)|(y==z)|(z==x))&~((x==y)&(y==z)))
        self.track('three_actions',(x!=y)&(y!=z)&(z!=x))
        lo=np.isin(x,old[:,0])
        hi=np.isin(y,old[:,1])
        mid=np.isin(z,old[:,2])
        self.track('known_roles',lo&hi&mid)
        self.track('same_LU_free_B',((x==old[2,0])&(y==old[2,1]))|((x==old[6,0])&(y==old[6,1])))
        self.track('same_LB_free_U',lo&mid)
        self.track('same_UB_free_L',hi&mid)
        base=np.minimum((x!=old[2,0]).astype('u1')+(y!=old[2,1]),
                        (x!=old[6,0]).astype('u1')+(y!=old[6,1]))
        dist=base+(~mid)
        for k in range(4):
            self.track('distance_'+str(k),dist==k)
        for k in range(8):
            free=''.join('LUB'[i]for i in range(3)if k&(1<<i)) or 'none'
            self.track('outside_'+free, (lo==bool(not k&1))&(hi==bool(not k&2))&(mid==bool(not k&4)))
        s=self.spec.reshape(-1)
        for p in (('P34_8','all_except_8'),('P31_540','all_except_540')):
            self.track(p[1],(self.spec&self.bit(p[0]))==0)
        require(self.small<self.prev<=self.large and len(self.prev)==8 and len(self.large)==540
                and self.totals['distance_0']==8 and self.totals['same_LU_free_B']==2*a
                and len(self.names)<=32 and sum(self.totals[k]for k in self.names if k.startswith('outside_'))==self.all
                and sum(self.totals[k]for k in self.names if k.startswith('distance_'))==self.all,
                'registered historical inventory and mutually exclusive distances')
        self.spec=s
        self.bits=np.array([self.bit(k)for k in self.names],np.uint32)

    def bit(self,key):
        return np.uint32(1<<self.names.index(key))

    def track(self,key,test):
        require(key not in self.names,'unique candidate pools')
        self.names.append(key)
        mask=np.broadcast_to(test,self.spec.shape)
        self.totals[key]=int(np.count_nonzero(mask))
        np.bitwise_or(self.spec,self.bit(key),out=self.spec,where=mask)

    def track_ids(self,key,ids):
        self.names.append(key)
        self.spec.ravel()[sorted(ids)]|=self.bit(key)
        self.totals[key]=len(ids)


def run(stage,verify):
    folder,prefix=STAGES[stage]
    sys.path.insert(0,str(HERE.parent/folder))
    scan,runner,ix,point,boot=[import_module(prefix+'_'+k)for k in ('scan','run','index','points','replay')]
    ix.install()
    grid=runner.open_grid()
    receipt,pos=ix.read_positions(grid=grid)
    prefix_id=scan.ROOT/'positions'/'accepted.json'
    sources={'scan':hashfile(grid[0]/'accepted.json'),'positions':hashfile(prefix_id),
             'script':hashfile(Path(__file__)),'panels':hashfile(HERE/'paired_panels.py')}
    pools=Pools(scan)
    offset,full,flags=pos['offsets'],pos['full'],pos['conditions']
    n=len(full)
    groups=np.repeat(np.arange(len(scan.GATES)),np.diff(offset).astype(int))
    triples=scan.coordinates(full).astype(np.int64)
    require(np.array_equal(full,scan.positions(triples))and len(groups)==n,'action order')
    views=pools.spec[full]
    fp=(flags&256)!=0
    both=(flags&512)!=0
    require(np.all(~both|fp)and np.all((flags&128)!=0),'complete action diagnostics')
    slots=[]
    outcomes=[]
    controls=[]
    bitmap=[]
    measure={}
    for d in scan.DS:
        record,part=ix.read_index(d,('slots',),grid)
        points,_=point.check(d,grid)
        joint,mats=boot.joint.read(d,('counts','against','mask'))
        pp.verify_counts(mats['counts'],mats['against'],mats['mask'],list(scan.REF).index('AP192'),d==scan.K)
        anchor=scan.ROOT/'overlap'/d/'accepted.json'
        proof=load(anchor)
        require(proof['stamp']==record['stamp']and len(proof['counts'])==len(scan.GATES)
                and points['design']['points']==n and joint['unique']==record['distinct'],'cube upstream '+d)
        for key,p in (('index',scan.run_dir(ix.tag(d))),('points',point.DEST/d),
                      ('paired',scan.run_dir(boot.joint.tag(d))),('overlap',anchor.parent)):
            sources[key+'_'+d]=hashfile(p/'accepted.json')
        slots.append(part['slots'])
        outcomes.append(mats['counts'][part['slots']])
        controls.append(mats['against'][part['slots']])
        bitmap.append(mats['mask'][part['slots']])
    scores=np.stack(slots,axis=1)
    score_code,first=np.unique(scores,axis=0,return_inverse=True)
    counts=np.stack(outcomes,axis=1)
    against=np.stack(controls,axis=1)
    mask=np.stack(bitmap,axis=1)
    worst=counts[:,:,0].min(axis=1)
    ids=np.arange(n)
    print(stage,'verified slots and comparisons',n,len(score_code),flush=True)
    for d in scan.DS:
        for k in ('counts','rank')+(('minimum',) if d!=scan.K else ()):
            measure[d+'_'+k]=[]
    stats=defaultdict(Counter)
    by_gate={}
    by_arm=np.zeros((3,scan.WIDTH,3),np.int64)
    raw_size=0
    for g in range(len(scan.GATES)):
        row=runner.read(grid,g,('raw','full','conditions',*measure))
        a,b=offset[g:g+2]
        raw=row['raw']
        cond=row['conditions']
        raw_size+=len(raw)
        require(np.array_equal(row['full'],full[a:b])and
            np.array_equal(cond[(cond&128)>0],flags[a:b]),'position and task flags')
        for k in measure:
            measure[k].append(row[k])
        code=pools.spec[raw]
        m=(code[:,None]&pools.bits[None])!=0
        tabs=np.column_stack((np.ones(len(cond),int),*((cond>>j)&1 for j in range(10))))
        for name,r in zip(pools.names,m.T.astype(np.int64)@tabs,strict=True):
            data=dict(zip(('raw',*scan.FIELDS[4:]),map(int,r),strict=True))
            by_gate[g,name]=data
            stats[name].update(data)
        xyz=scan.coordinates(raw)
        for j in range(3):
            by_arm[j,:,0]+=np.bincount(xyz[:,j],minlength=scan.WIDTH)
            by_arm[j,:,1]+=np.bincount(xyz[(cond&1)!=0,j],minlength=scan.WIDTH)
            by_arm[j,:,2]+=np.bincount(xyz[(cond&128)!=0,j],minlength=scan.WIDTH)
    for k in measure:
        measure[k]=np.concatenate(measure[k],axis=0)
    require(all(stats['all'][k]==grid[1]['stats'][k]for k in stats['all'])and
            all(v.sum(0).tolist()==[raw_size,stats['all']['all12'],n]for v in by_arm),'whole-cube marginals')
    manifest={}
    path=scan.OUT/'tree'
    def table(name,rows,limit=2000):
        pp.public(path,name,rows,verify,manifest,limit)
    def best(sel):
        if not len(sel):
            return None
        return int(sel[np.lexsort((sel,-counts[sel,:,0].sum(1),-both[sel].astype(int),-worst[sel]))[0]])
    def summary(sel):
        i=best(sel)
        high=sel[worst[sel]>1000]
        distinct=len(np.unique(first[sel]))
        joint=np.unpackbits(np.bitwise_and.reduce(mask[high],axis=0),axis=1).sum(axis=1)if len(high)else ['']*3
        return dict(full=len(sel),different_scores=distinct,over_half=len(high),
                    different_over_half=len(np.unique(first[high])),drop_both_over_half=int(both[high].sum()),
                    gates=int(len(np.unique(groups[sel]))),high_gates=int(len(np.unique(groups[high]))),
                    triples=len(np.unique(full[sel])),high_triples=len(np.unique(full[high])),
                    best24=int(worst[i])if i is not None else '',position=i if i is not None else '',
                    best21=int(counts[sel,:,1].min(1).max())if len(sel)else '',
                    bestAP192=int(counts[sel,:,2].min(1).max())if len(sel)else '',
                    **{d+'_intersection':int(v)if len(high)else ''for d,v in zip(scan.DS,joint)})
    def mark(i):
        key=scan.key(int(groups[i]))
        entry=dict(position=i,nominal=int(pos['nominal'][i]),cell=int(full[i]),**key,
            **{k:scan.ARMS[triples[i,j]]for j,k in enumerate(ROLES)},
            distance=next(k for k in range(4)if views[i]&pools.bit('distance_'+str(k))),
            old_2=int(full[i]in pools.small),old_8=int(full[i]in pools.prev),old_540=int(full[i]in pools.large),
            score=int(first[i]),drop_fp=int(fp[i]),drop_both=int(both[i]),minimum=int(worst[i]))
        for j,d in enumerate(scan.DS):
            q=measure[d+'_counts'][i].tolist()+measure[d+'_rank'][i].tolist()
            entry.update({d+'_'+name:v for name,v in zip(METRIC,q,strict=True)})
            if d!=scan.K:
                entry.update({d+'_least_'+name:v for name,v in zip(('micro','fp','AUROC'),
                            measure[d+'_minimum'][i].tolist(),strict=True)})
            entry.update({d+'_'+name:int(counts[i,j,k])for k,name in enumerate(pp.FIELDS)})
        return entry
    def panels():
        for name,bit in zip(pools.names,pools.bits):
            sel=ids[(views&bit)!=0]
            require(len(sel)==stats[name]['spare_iso_omit'],'pool mask')
            yield dict(pool=name,candidates=pools.totals[name],states=pools.totals[name]*len(scan.GATES),
                        **stats[name],**summary(sel))
    def static():
        for j,role in enumerate(ROLES):
            for a,arm in enumerate(scan.ARMS):
                sel=ids[triples[:,j]==a]
                yield dict(role=role,arm=arm,states=len(scan.GATES)*scan.WIDTH**2,
                           raw=int(by_arm[j,a,0]),all12=int(by_arm[j,a,1]),**summary(sel))
    def crossing():
        for cell,sel in pp.groups(full):
            x=scan.coordinates(np.array([cell]))[0]
            yield dict(cell=cell,**dict(zip(ROLES,[scan.ARMS[k]for k in x])),**summary(sel))
    def gate_rows():
        for g,(a,b) in enumerate(zip(offset,offset[1:])):
            for name,bit in zip(pools.names,pools.bits):
                sel=ids[a:b][(views[a:b]&bit)!=0]
                yield dict(**scan.key(g),pool=name,states=pools.totals[name],
                           **by_gate[g,name],**summary(sel))
    def frontier():
        for g,(a,b) in enumerate(zip(offset,offset[1:])):
            ref={}
            for name in ('two','P34_8','P31_540','known_roles','same_LU_free_B',
                         'all_except_8','all_except_540','all'):
                sel=ids[a:b][(views[a:b]&pools.bit(name))!=0]
                ref[name]=best(sel)
            yield dict(**scan.key(g),**{k:(int(worst[i])if i is not None else '')for k,i in ref.items()},
                       **{k+'_id':(i if i is not None else '')for k,i in ref.items()})
    def challengers():
        for j,name in enumerate(scan.REF):
            x=against[:,:,j].min(axis=1)
            b=best(ids)
            yield dict(arm=name,full=n,strict=int((x>1000).sum()),
               distinct_strict=len(np.unique(first[x>1000])),peak=int(x.max()),ties=int((x==x.max()).sum()),
               **{d+'_at_winner':int(against[b,k,j])for k,d in enumerate(scan.DS)})
    table('pools',panels())
    table('positions',(mark(int(i))for i in ids))
    table('over_half',(mark(int(i))for i in ids[worst>1000]))
    table('decisions',frontier())
    table('gate_pool',gate_rows())
    table('support',static())
    table('triples',crossing())
    table('controls',challengers())
    report=dict(stage=stage,sources=sources,tables=manifest,gates=len(scan.GATES),
        states=len(scan.GATES)*pools.all,raw=raw_size,outcome=summary(ids))
    scan.h.s.rs.fixed(scan.ROOT/'tree_summary.json',dict(report=report,stamp=digest(report)),verify)
    print('accepted',stage,verify,report['outcome'],digest(report),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=tuple(STAGES))
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    run(args.stage,args.verify)
