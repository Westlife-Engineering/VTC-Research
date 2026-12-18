"""Full-rank factorial contrasts and matched edges among the P19 endpoints."""
from itertools import product

from extension.spatial_coverage.wc_routes import (
    ARMS, CELLS, D, A, DESIGN, WEIGHT, SUPPRESSION,
)

GRID=tuple(CELLS.values())
STATES=('average','on','beta','local','beta*local')
COEFFICIENTS=((1,1,1,1,1),(-4,1,1,1,1),(0,-1,-1,1,1),(0,-1,1,-1,1),(0,1,-1,-1,1))
REFERENCES=('AP192','FL_plain','WC01','WC05','ST','AN','D','V','AN16',
            'D1_neighbors_10','AnomalyDINO672','PatchCore224')


def contrasts():
    """Scale signs so that positive and negative weights each have unit mass."""
    terms=[]
    for dd,aa,ww,s in product((0,1),(0,1),(0,1),range(5)):
        if not (dd or aa or ww or s):
            continue
        fields=[name for use,name in ((dd,'D'),(aa,'A'),(ww,'lambda'),(s,STATES[s])) if use]
        part=[]
        for (d,a,w,b,n),arm in CELLS.items():
            sign=((-1 if dd and d==D[0] else 1) *
                  (-1 if aa and a==A[0] else 1) *
                  (-1 if ww and w==WEIGHT[0] else 1))
            value=sign*COEFFICIENTS[s][SUPPRESSION.index((b,n))]
            if value:
                part.append((arm,value))
        mass=sum(max(x,0) for _,x in part)
        terms.append(('*'.join(fields),[(arm,x/mass) for arm,x in part]))
    return terms


def axes():
    """Edges of the response surface, oriented towards the named treatment."""
    axis={}
    def add(k,left,right):
        axis.setdefault(k,[]).append((left,right))
    def path(k,arms):
        for old,new in zip(arms,arms[1:]):
            add(k,new,old)

    for d,a,w in product(D,A,WEIGHT):
        def cell(b,n):
            return CELLS[d,a,w,b,n]
        for b,n in SUPPRESSION:
            if d==D[-1]:
                add('D',cell(b,n),CELLS[D[0],a,w,b,n])
            if a==A[-1]:
                add('A',cell(b,n),CELLS[d,A[0],w,b,n])
            if w==WEIGHT[-1]:
                add('lambda',cell(b,n),CELLS[d,a,WEIGHT[0],b,n])
            if b:
                add('on',cell(b,n),cell(0.,False))
                if n:
                    add('local',cell(b,True),cell(b,False))
                if b==4.:
                    add('beta',cell(4.,n),cell(.25,n))
    pure=[r['arm'] for r in DESIGN if r['group']=='spatial']
    path('variance',pure)
    for v,reference in ((3.,'WC01'),('inf','WC05')):
        top=[r['arm'] for r in DESIGN if r['group']=='demand' and r['v']==v]
        for arm in top:
            add('weight',arm,reference)
        path('weight_size',top)
    for a in A:
        def order(v):
            return sorted((r['lam'],r['arm']) for r in DESIGN
                          if r['v']==v and not r['beta'] and not r['k']
                          and r['anomaly']==a and r['lam'])
        local=order(3.)
        path('lambda_detail',['WC01']+[arm for _,arm in local])
        add('space_at_four',dict(local)[4.],dict(order('inf'))[4.])
    return axis


def comparisons():
    return ({ref:[(arm,ref) for arm in ARMS if arm!=ref] for ref in REFERENCES}
            | {'axis_'+label:edges for label,edges in axes().items()})
