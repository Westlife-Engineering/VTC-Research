"""P22. Six official partitions, retaining all parameter labels and exact same-answer witnesses."""
import csv
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

DIR=Path(__file__).resolve().parent
EXT=DIR.parent
sys.path[:0]=[str(EXT),str(EXT/'level_steps')]
import step_assess as steps
from step_assess import rs
from common6 import ALL,DS,R,cohort,digest,run_dir,keyset,require,hashfile,load,csv_rows
from analysis6 import checked_csv
from verification.archived import install
from statistics6 import read_calibration,calibrate
from control_bands import CONTROLS as TWELVE

ROOT=R/'extension'/'pressure'
OUT=DIR/'results'/'grid'
LOCK=ROOT/'grid.json'
OTHER=('PA_mean5','PA_soft5','PA_image','PA_patch','PA_local','DP_plain','DP_ap',
       'DP_question','FL_plain','CA_only','CA_res','CA_rank')
REF=TWELVE+OTHER
BENCH=('D','PatchCore224','AnomalyDINO672')
NAMES=('V','AN','ST','DY','AN16','AP192','SETS_VLM','ADORE_SINGLE','ADORE_RANK',
       'D1_neighbors_5','D1_neighbors_10','D2_slope_1p5','A2_block_8','A2_block_16',
       'A2_block_24','A3_mid_weight_0p75','B1','B_progress_linear_max_0p2',
       'B_progress_linear_max_1','B_local_count_scale_2')
SIGNALS=('MS1339','MS0025','MS0924','MS1266')
SIMPLE={'P1':('adaptive',537),'P2':('context',726),'P3':('severity',495),
        'P4':('conditional',8866),'P8':('scales',2356)}
TRIPLE={'P6':('localref','localref',1228),'P7':('model','model',1381),
        'P9b':('elastic','elastic',4301),'P11':('match','match',2113),
        'P12':('moment','moment',2521),'P13':('channel','channel',1849),
        'P15':('equal','equal',561),'P18':('proxy','proxy',2585),
        'P18d':('consensus','vote',1321),'P20':('split-width','width',2352),
        'P20b':('tier','tier',2839)}
WITNESS={'P12':'MP0000','P13':'TR0000','P15':'EQ0000','P18':'PX0000','P18d':'VT0000',
         'P20':'SW1251','P20b':'TT0000'}
FAMILIES=('static','P5',*SIMPLE,*TRIPLE,'P18c','P20e')
FULL=37398
SEP='__'


def source(d,group):
    if group in ('P1','P2','P3'):
        return R/'extension'/SIMPLE[group][0]/'statistics'/d
    if group=='P4':
        return run_dir('conditional-stat-'+d)/'analysis'
    if group=='P18c':
        return run_dir('offset-sweep-'+d)
    name=TRIPLE[group][1] if group in TRIPLE else {
          'P8':'scales','P20e':'steps','static':'static','P5':'static'}[group]
    return run_dir(name+'-assess-'+d)/'report'


def read_quality(d,group):
    base=source(d,group)
    receipt=load(base/'accepted.json')
    key='quality.csv' if group=='P18c' else 'quality'
    f=base/'quality.csv'
    require(hashfile(f)==receipt['files'][key]['sha256'],'quality changed '+group)
    with f.open() as h:
        for row in csv.DictReader(h):
            require(row['dataset']==d,'dataset')
            if group=='P18c':
                if row['kind']!='actual':
                    continue
                row['arm']=row['signal']+'_'+row['high_arm']
            yield row


def title(group,arm):
    return arm if group in ('static','P5') else group+SEP+arm


def rowname(group,a):
    if group=='static':
        return 'reference' if a in BENCH else 'base' if a in ALL else 'F155'
    return group


def early(group):
    return {v['arm'] for v in csv_rows(EXT/'results/equivalence.csv')
               if v['scope']=='all' and v['stage']==group and v['kind']=='selector'}


def matrix(tag,q,ph,d):
    folder=run_dir(tag)
    receipt=load(folder/'accepted.json')
    arm=tuple(receipt['arms'])
    require(receipt['dataset']==d and receipt['phase']==ph and
            receipt.get('order',receipt.get('keys'))==keyset(q) and arm[:64]==ALL and
            len(arm)==len(set(arm)) and (receipt.get('run')==folder.name or
            (tag.startswith('scales-') and receipt.get('name')==tag)),'wrong source '+tag)
    path=folder/'scores.npy'
    require(hashfile(path)==receipt.get('scores',receipt.get('scores_sha256')),'source score '+tag)
    values=np.load(path,mmap_mode='r',allow_pickle=False)
    require(values.dtype==np.float64 and values.shape==(len(q),len(arm)),'source scores')
    cuts=None
    if ph=='cal':
        where=folder/'cuts.json'
        require(hashfile(where)==receipt.get('cuts',receipt.get('cuts_sha256')),'cuts '+tag)
        cuts=read_calibration(where)
        require(tuple(cuts.arm_ids)==arm,'cut order')
    return arm,values,cuts.cuts if cuts else None


def select(group,a):
    if group=='static':
        require(len(a)==219,'factor')
        return slice(0,219)
    if group=='P5':
        require(a[64:]==OTHER,'P5')
        return slice(64,76)
    if group in SIMPLE:
        size=SIMPLE[group][1]
        if group in ('P1','P2','P3'):
            require(set(a[64:64+size])==early(group),'witness mismatch')
            return slice(64,64+size)
        if group=='P4':
            require(a[221:223]==('NORMAL_LOW','NORMAL_HIGH') and
                    a[223:]==tuple(f'CT{j:04d}' for j in range(1,8865)),'P4 grid')
        else:
            require(a[219:]==tuple(f'SC{j:04d}' for j in range(1,2357)),'P8 grid')
        return slice(len(a)-size,len(a))
    n=TRIPLE[group][2]
    mids=a[64:64+n]
    require(len(a)==64+n*3 and a[64+n:]==tuple(prefix+k for prefix in ('ONLY_','REM_') for k in mids),
            'triple '+group)
    return slice(64,64+n)


def labels():
    labels={}
    for name in ('extra','challenge',*(v[0] for v in SIMPLE.values()),*(v[0] for v in TRIPLE.values())):
        group=FAMILIES[len(labels)]
        arms=tuple(load(run_dir(name+'-cal-VisA')/'accepted.json')['arms'])
        labels[group]=arms[select(group,arms)]
    labels['P18c']=tuple(s+'_'+k for s in SIGNALS for k in NAMES)
    labels['P20e']=steps.p.PATHS
    require(tuple(labels)==FAMILIES and sum(map(len,labels.values()))==FULL,'label coverage')
    return labels


def ids(labels):
    return tuple(title(k,a) for k,arms in labels.items() for a in arms)


def replay18(d,ph,q,anchor,names):
    tag='shape-'+ph+'-'+d
    folder=run_dir(tag)
    rec=load(folder/'accepted.json')
    meta=load(folder/'maps.json')
    require(hashfile(folder/'maps.json')==rec['maps'] and rec['stamp']==meta['stamp'] and
            meta['order']==rec['order']==keyset(q) and meta['run']==rec['run']==folder.name and
            all(hashfile(folder/(k+'.npy'))==h for k,h in meta['files'].items()) and
            all(hashfile(run_dir(k)/'accepted.json')==v for k,v in rec['scope']['inputs'].items()),
            'risk parent')
    high=np.load(folder/'normalized.npy',mmap_mode='r',allow_pickle=False)[:,[meta['columns'].index(a) for a in SIGNALS]]
    require(np.isfinite(high).all() and high.shape==(len(q),4),'risk columns')
    x=np.where((high>=2.)[:,:,None],anchor[:,None,[ALL.index(a) for a in NAMES]],
               anchor[:,ALL.index('SETS_VLM'),None,None]).reshape(len(q),80)
    expected=None
    if ph=='cal':
        folder=source(d,'P18c')
        where=folder/'centers.csv'
        require(hashfile(where)==load(folder/'accepted.json')['files']['centers.csv']['sha256'],'centers')
        expected={}
        for r in csv_rows(where):
            if r['kind']=='actual':
                expected.setdefault(r['category'],{})[r['signal']+'_'+r['high_arm']]=float(r['cut'])
        require(all(set(v)==set(names) for v in expected.values()),'P18c cut membership')
    return x,expected


def replay20(d,ph,q,anchor):
    stamp=steps.check()
    items,x,_=steps.s.data(ph,d,load(steps.LOCK)['spec']['parent'])
    require(items==q and np.array_equal(x[:,:64],anchor),'P20e source')
    expected=None
    if ph=='cal':
        folder=run_dir('steps-cal-'+d)
        cfg=load(folder/'accepted.json')
        require(cfg['stamp']==stamp and cfg['cuts']==hashfile(folder/'cuts.json'),'P20e calibration')
        expected=read_calibration(folder/'cuts.json').cuts
    return x[:,64:64+len(steps.p.PATHS)],expected


def blocks(d,ph,q,labels):
    anchor=None
    for group,names in labels.items():
        if group=='P18c':
            v,cuts=replay18(d,ph,q,anchor,names)
        elif group=='P20e':
            v,cuts=replay20(d,ph,q,anchor)
        else:
            stub=prefix(group)
            arm,arr,cuts=matrix(stub+'-'+ph+'-'+d,q,ph,d)
            if anchor is None:
                anchor=arr[:,:64].copy()
            require(np.array_equal(anchor,arr[:,:64]),'common columns '+group)
            sl=select(group,arm)
            require(arm[sl]==names,'unexpected columns '+group)
            v=arr[:,sl]
        require(v.shape==(len(q),len(names)) and np.isfinite(v).all(),'incomplete block '+group)
        yield group,names,v,cuts


def prefix(group):
    if group in ('static','P5'):
        return 'extra' if group=='static' else 'challenge'
    return (SIMPLE[group] if group in SIMPLE else TRIPLE[group])[0]


def sources(d):
    return tuple(prefix(g)+'-'+ph+'-'+d for g in FAMILIES[:-2] for ph in ('cal','test'))+(
        'shape-cal-'+d,'shape-test-'+d,'offset-sweep-'+d,'steps-cal-'+d,'steps-assess-'+d)


def assemble(d,ph,lab):
    q=cohort(d,ph)[1]
    mat=np.empty((len(q),FULL),np.float64)
    expected={}
    lo=0
    for g,names,x,cuts in blocks(d,ph,q,lab):
        hi=lo+len(names)
        mat[:,lo:hi]=x
        if ph=='cal':
            require(set(cuts)==set(t['category'] for t in q),'cal products '+g)
            for c,z in cuts.items():
                expected.setdefault(c,[]).extend(float(z[k]) for k in names)
        print(d,ph,g,len(names),lo,hi,flush=True)
        lo=hi
    keys=ids(lab)
    require(lo==FULL==len(set(keys)) and keys[:64]==ALL and set(REF)<=set(keys),'columns')
    witness=keys.index('P3__Z4_post_three_1_0_above')
    for g,k in WITNESS.items():
        require(np.array_equal(mat[:,witness],mat[:,keys.index(title(g,k))]),'P3 mismatch '+g)
    if ph=='cal':
        for c,cuts in expected.items():
            z=mat[[t['category']==c for t in q]]
            p=(95*len(z)+99)//100-1
            require(np.array_equal(np.partition(z,p,axis=0)[p],cuts),'original threshold drift '+d+'/'+c)
    return q,mat,expected


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',choices=DS)
    ap.add_argument('--phase',choices=('cal','test','both'),default='both')
    args=ap.parse_args()
    install()
    l=labels()
    for ph in (('cal','test') if args.phase=='both' else (args.phase,)):
        q,x,_=assemble(args.dataset,ph,l)
        print('verified',ph,x.shape,flush=True)
        del x
