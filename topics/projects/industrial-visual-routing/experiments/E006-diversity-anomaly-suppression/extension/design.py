"""Extension-only grid. Factor cells alias previously verified endpoints by construction."""
from itertools import product
from pathlib import Path
from common6 import ALL, DS, HERE, R, require
from extra_routes import GRID as AXES, ANCHORS as ORDER_ANCHORS
from analysis6 import tabulate

DIR=HERE/'extension'
OUT=DIR/'results'
RUN=R/'extension'
BASE='ed8f99f8358214016bcd9b6b6eb99c17db73150f'
B0=('off','base')
STATES=[B0,('fixed','base'),('linear','base'),('fixed','rank'),('linear','rank')]
D={'base':'O','res':'R','weighted':'W'}
A={'base':'O','mid':'M','ap':'P','late':'H','fusion':'F','norm':'N'}
B={'off':'Z','fixed':'F','linear':'L'}
C={'base':'O','raw':'U','rank':'R'}
S={'off':0.,'fixed':.1,'linear':.2}
NEW={}
MATCH={}
CELLS={}
ALL_ROWS=[]


def fmt(v):
    return str(v).replace('.','p')


def add(d,a,lam,b,c,role,anchor=None,strength=None):
    key=(d,a,lam,b,c)
    spec=dict(d=d,a=a,lam=float(lam),b=b,c=c,strength=S[b] if strength is None else strength)
    code='X_'+D[d]+A[a]+'_'+fmt(lam)+'_'+B[b]+C[c]
    name=anchor or code
    if name in ALL:
        require(name not in MATCH,'duplicate historical alias')
        MATCH[name]=spec
    else:
        require(name not in NEW and name not in AXES,'duplicate new name')
        NEW[name]=spec
    if role=='factorial':
        CELLS[key]=name
    ALL_ROWS.append(dict(arm=name,source='reuse' if name in ALL else 'new',role=role,
                         axis='',value='',**spec))
    return name


for arm,(family,value) in AXES.items():
    ALL_ROWS.append(dict(arm=arm,source='new',role='one_axis',axis=family,value=value,
                         d='',a='',lam='',b='',c='',strength=''))

REUSE={
    ('base','base',4,'off','base'):'ST',
    ('res','base',4,'off','base'):'D1_neighbors_10',
    ('base','mid',4,'off','base'):'A2_block_16',
    ('base','base',4,'fixed','base'):'B1',
    ('base','base',4,'linear','base'):'B_progress_linear_max_0p2',
    ('base','fusion',4,'off','base'):'A3_mid_weight_0p75',
    ('base','late',4,'off','base'):'A2_block_24',
    ('weighted','base',4,'off','base'):'D2_slope_1p5',
}

for d,a,lam,state in product(('base','res'),('base','mid','ap'),(2,4,8),STATES):
    key=d,a,lam,*state
    add(*key,'factorial',REUSE.get(key))
for d,a in product(D,('base','mid','ap','fusion','late')):
    key=d,a,4,*B0
    if key not in CELLS:
        add(*key,'bridge',REUSE.get(key))
for lam in (.25,.5,1,3,6,12,16,32,64):
    add('base','base',lam,*B0,'weight')
for b in ('fixed','linear'):
    add('base','base',4,b,'raw','coverage')
for d in ('base','res'):
    add(d,'norm',4,*B0,'norm')
add('base','base',4,'fixed','base','regression','DY',1.)
add('base','base',0,*B0,'regression','V')
ADDED=tuple(AXES)+tuple(NEW)
COMBINED=ALL+ADDED
SHARED=tuple(dict.fromkeys((*ORDER_ANCHORS,*MATCH)))
require(len(AXES)==51 and len(NEW)==104 and len(ADDED)==155 and len(CELLS)==90
        and len(set(COMBINED))==219 and len(MATCH)==10,'incomplete study grid')
REFS=('ST','AN','AP192','D1_neighbors_10','AN16','V','D','AnomalyDINO672','PatchCore224')
PAIRS=tuple(product(ADDED,REFS))


def matrix():
    return tabulate(ALL_ROWS)


if __name__=='__main__':
    target=DIR/'grid.csv'
    data=matrix()
    if not target.exists():
        with target.open('xb') as f:
            f.write(data)
    require(target.read_bytes()==data,'published grid differs')
    print(len(ADDED),'new',len(COMBINED),'total',len(CELLS),'cells',len(SHARED),'order checks')
