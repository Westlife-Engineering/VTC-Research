"""DScale9 synthetic controls. Enumerate identities independently of the DP."""
from collections import Counter
from itertools import permutations
from math import comb
from random import Random
import unittest

from lt import balance_panels as bp


class BalancePanels(unittest.TestCase):
    def test_multinomial_counts(self):
        # Eight unique rows, allocate two then three then one into disjoint subsets.
        allocations = list(bp.allocations((3,3,2),(2,3,1)))
        self.assertEqual(sum(k for _,k in allocations),comb(8,2)*comb(6,3)*comb(3,1))
        for cells,_ in allocations:
            self.assertEqual(tuple(sum(cells[i:i+3]) for i in (0,3,6)),(2,3,1))
            self.assertTrue(all(sum(cells[j::3])<=cap for j,cap in enumerate((3,3,2))))

    def test_brute_force_uniform_assignment_moments(self):
        # One from each product in windows 0 and 2, one from a only in window 1.
        stock = {'a':(1,2,1),'b':(2,2,1)}
        needs = {'a':(1,1,1),'b':(1,0,1)}
        target = (1,1,0,0,0,1,1,1,0)
        rule = dict(a=True,b=False)
        hits = []
        for a in permutations(range(4),3):
            for b in permutations(range(5),2):
                x = ['nyyi'[k] for k in a]
                y = ['nnyyi'[k] for k in b]
                if x[1]!='i' or any({x[t],y[u]}!={'n','y'} for u,t in enumerate((0,2))):
                    continue
                hits.append(x.count('y')+y.count('n'))
        self.assertGreater(len(set(hits)),1)
        for seed in range(8):
            take,stats = bp.conditional(stock,needs,target,rule,Random(seed))
            self.assertEqual(stats,dict(ways=len(hits),first=sum(hits),second=sum(v*v for v in hits)))
            self.assertEqual(tuple(sum(x) for x in zip(*take.values())),target)
            for c,sel in take.items():
                self.assertEqual(tuple(sum(sel[i:i+3]) for i in (0,3,6)),needs[c])
                self.assertTrue(all(sum(sel[j::3])<=cap for j,cap in enumerate(stock[c])))

    def test_no_double_use(self):
        with self.assertRaisesRegex(ValueError,'no conditional assignment'):
            bp.conditional({'a':(0,1,0)}, {'a':(1,1,0)}, (0,1,0,0,1,0,0,0,0), {'a':True}, Random(42))

    def test_seed_repeatability(self):
        args = ({c:(2,2,2) for c in 'abc'}, {c:(1,1,1) for c in 'abc'},
                (1,1,1)*3, dict(a=True,b=False,c=False))
        self.assertEqual(bp.conditional(*args,Random(42)),bp.conditional(*args,Random(42)))

    def test_position_counts(self):
        states = ['normal','visible','invisible','visible']*192
        totals = Counter()
        for w in range(3):
            old = bp.replay_positions(w,states)
            self.assertEqual(len(old),(207,208,207)[w])
            for j in range(0,len(states),8):
                self.assertIn(sum(i in old for i in range(j,j+8)),(2,3))
            totals.update((i%3,states[i]) for i in old)
        self.assertEqual(totals,{(i,s):n for s,counts in bp.diff.REPEATS.items() for i,n in enumerate(counts)})

    def test_arrangement_pairs_overlapping_old(self):
        states = ['normal','visible','invisible','visible']*576
        bins,control = {},{}
        seq = []
        for w in range(3):
            old = bp.replay_positions(w,states[:768])
            for i,s in enumerate(states[:768]):
                src = 'prefix' if i in old else 'new'
                cell = (w,src,bp.ROUTES[i%3],s,'C1')
                gid = f'g{w}_{i}'
                bins.setdefault(cell,[]).append(gid)
                if i in old:
                    control.setdefault(cell,[]).append(gid if i%2 else 'r'+gid)
                seq.append((src,s))
        a,b = bp.arrange(bins,control,states)
        self.assertEqual(len(set(a)),len(a))
        self.assertEqual(len(set(b)),len(b))
        self.assertEqual(sum(g==h for g,h in zip(a,b)),len(set(a)&set(b)))
        self.assertTrue(all(g==h for (src,_),g,h in zip(seq,a,b) if src=='new'))


def review(folder):
    """Optional, non-building second pass. Recount using forward polynomial products."""
    from hashlib import sha256
    from itertools import product
    from math import factorial, prod, sqrt
    import json
    import os
    from pathlib import Path
    d = Path(folder)
    root = Path(os.environ['LT_ROOT'])
    assert __debug__ and d.resolve()==d and d.parent==root/'scores' and d.name.startswith('balance-panels-')
    metadata = json.loads((d/'summary.json').read_bytes())

    def read(path,digest):
        payload = path.read_bytes()
        assert sha256(payload).hexdigest()==digest
        return payload.splitlines(keepends=True)

    old,new = [read(root/'manifests'/(name+'.jsonl'),metadata['inputs'][name])
               for name in ('a2_original_3072','scale_new_2304')]
    a,b = [read(d/(name+'.jsonl'),metadata['manifests'][name])
           for name in ('balance_matched_2304','balance_random_2304')]
    assert len(old)==3072 and len(new)==len(a)==len(b)==2304
    assert len(set(old+new))==5376
    lookup = {line:i%3 for i,line in enumerate(old+new)}
    owner = set(old)
    for arm in (a,b):
        assert len({json.loads(r)['group_id'] for r in arm})==2304
        assert all(lookup[r]==i%3 for i,r in enumerate(arm))
        assert sum(r in owner for r in arm)==622
    assert all((x in owner and y in owner) or (x==y and x not in owner) for x,y in zip(a,b))
    states = ('normal','visible','invisible')
    def parse(rows):
        return [(i%3,v['camera'],v['category'],states.index(v['visibility']),r in owner,i//768)
                for i,r in enumerate(rows) for v in (json.loads(r),)]
    prefix,source,left,right = map(parse,(old,new,a,b))
    counts = Counter((p,s==1) for _,_,p,s,_,_ in source)
    rule = {p:counts[p,True]>counts[p,False] for p,_ in counts}
    assert rule==metadata['rule']
    for x,y,z in zip(left,right,source):
        assert x[:2]==y[:2] and x[3:]==y[3:] and x[3]==z[3]
    assert Counter((w,r,c,p,t) for r,c,p,_,t,w in left)==Counter((w,r,c,p,t) for r,c,p,_,t,w in right)
    totals = Counter((w,p,s==1) for _,_,p,s,_,w in left)
    assert len(totals)==144 and set(totals.values())=={16}
    for i in range(0,2304,8):
        assert Counter(x[3] for x in left[i:i+8])=={0:2,1:4,2:2}
        assert sum(x[4] for x in left[i:i+8]) in (2,3)
    for w,n in enumerate((207,208,207)):
        assert sum(x[4] for x in left[w*768:(w+1)*768])==n
        for k in range(3):
            assert Counter(x[3] for x in left[w*768+k:(w+1)*768:3])=={0:64,1:128,2:64}
    for k,expected in enumerate(((37,113,57),(36,114,58),(36,113,58))):
        assert Counter(x[3] for x in left[k::3] if x[4])==dict(enumerate(expected))

    def hits(rows):
        return sum(rule[p]==(s==1) for _,_,p,s,_,_ in rows)
    fixed = hits([x for x in left if not x[4]])
    mean,variance = fixed,0
    for k,cam in sorted({x[:2] for x in left}):
        caps = Counter((p,s) for r,c,p,s,_,_ in prefix if (r,c)==(k,cam))
        selected = [x for x in left if x[:2]==(k,cam) and x[4]]
        q = Counter((x[2],x[5]) for x in selected)
        bounds = Counter(3*x[5]+x[3] for x in selected)
        goal = tuple(bounds[i] for i in range(9))
        init = (0,)*9
        polynomial = {init:(1,0,0)}
        for p in sorted({x[2] for x in selected},key=lambda p:-sum(q[p,w] for w in range(3))):
            table = {}
            stock = [caps[p,s] for s in range(3)]
            choices = []
            for w in range(3):
                n = q[p,w]
                choices.append([(i,j,n-i-j) for i in range(n+1) for j in range(n-i+1)])
            for triple in product(*choices):
                powers = sum(triple,())
                remain = [v-sum(powers[s::3]) for s,v in enumerate(stock)]
                if min(remain)<0:
                    continue
                mult = prod(map(factorial,stock))//prod(map(factorial,tuple(remain)+powers))
                hit = sum(v for j,v in enumerate(powers) if (j%3==1)==rule[p])
                for point,(n,u,v) in polynomial.items():
                    z = tuple(x+y for x,y in zip(point,powers))
                    if any(b>a for a,b in zip(goal,z)):
                        continue
                    t = table.setdefault(z,[0,0,0])
                    t[0] += mult*n
                    t[1] += mult*(u+n*hit)
                    t[2] += mult*(v+hit*(2*u+n*hit))
            polynomial = table
        n,u,v = polynomial[goal]
        lane = ('global','div','pool')[k]+'/'+cam
        assert dict(ways=n,first=u,second=v)==metadata['conditional']['components'][lane]
        mean += u/n
        variance += (v*n-u*u)/(n*n)
        print(lane,'ways',n)
    assert abs(mean-metadata['conditional']['expected'])<1e-9
    assert abs(sqrt(variance)-metadata['conditional']['sd'])<1e-9
    print('fixed',fixed,'matched',hits(left),'random',hits(right),'mean',mean,'sd',sqrt(variance))


if __name__ == '__main__':
    import sys
    if len(sys.argv)==3 and sys.argv[1]=='--review':
        review(sys.argv[2])
    else:
        unittest.main()
