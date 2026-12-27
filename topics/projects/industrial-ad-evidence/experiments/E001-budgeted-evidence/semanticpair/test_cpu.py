import unittest
from itertools import product
import numpy as np
from PIL import Image
from semanticpair.cards import AMPS,SIDES,CODES,COLOUR,SIGN,pair,features,card
from semanticpair.score import panel


class TestFactors(unittest.TestCase):
    def test_card(self):
        rng = np.random.default_rng(11)
        x,y = [Image.fromarray(rng.integers(0,256,size=(56,56,3),dtype=np.uint8)) for _ in range(2)]
        for side,k in product(SIDES,AMPS):
            a,b = pair(x,x,k,side)
            self.assertEqual(features(a,b)["redblue"],20*k)
            self.assertLess(abs(features(a,b)["y_code"]),.2)
            a,b = pair(x,y,k,side)
            c,d = pair(y,x,-k,side)
            self.assertEqual(card(a,b,1).tobytes(),card(c,d,-1).tobytes())
            self.assertEqual(card(a,b,-1).tobytes(),card(c,d,1).tobytes())

    def test_encoding(self):
        for fail in ("","code","word","side","constant"):
            rows = []
            for o,w,c in product((1,-1),COLOUR,CODES):
                d = {"code":SIGN[c],"word":1 if w=="red" else -1,"side":o}
                truth = np.prod(list(d.values()))
                gap = truth*d.get(fail,1) if fail!="constant" else -1
                rows.append(dict(id="a",order=o,word=w,code=c,gap=gap,ok=int(gap*truth>0)))
            stat = panel(rows)
            self.assertEqual(stat["passed"],int(not fail))
            self.assertEqual(stat["signal"],int(not fail))
            if fail:
                self.assertEqual(stat["accuracy"],.5)
            else:
                self.assertEqual(stat["flip_right"],1.)

    def test_order_subtract(self):
        from semanticpair.paired import contrasts
        data = []
        for o in (1,-1):
            obs = {}
            for c,w in product(CODES,COLOUR):
                semantic = 2 if w=="red" else -2
                delta = 3+SIGN[c]*(5+semantic*o)+o
                obs[w+"."+c] = {"gap":delta}
            data.append(dict(order=o,obs=obs))
        got = contrasts(data)
        for w in COLOUR:
            self.assertEqual(got[w]["letter"],3)
            self.assertEqual(got[w]["side_bias"],5)
            self.assertEqual(got[w]["ord"],1)
            self.assertEqual(got[w]["avg"],2 if w=="red" else -2)

    def test_factorial(self):
        from semanticpair.cross_score import reduce,LIST,POLAR
        for mechanism in ("header","listing","default","match"):
            rows = []
            for w,ls,h,o in product(COLOUR,LIST,POLAR,(1,-1)):
                a = POLAR[h]
                b = POLAR.get(ls,1)
                target = (1 if w=="red" else -1)*o
                expected = {"header":a,"listing":b,"default":1,"match":a*b}[mechanism]
                r = dict(id="a",word=w,order=o,listing=ls,head=h,gap=target*expected,
                         margin=a*expected,content=expected)
                r.update(dict.fromkeys(("correct","tie","free","in_pair","mass","t5","t10","t20","aligned"),0.))
                rows.append(r)
            _,out,terms = reduce(rows,"single","AB",["a"])
            for name in ("header","listing","default","match"):
                self.assertEqual(terms[name],int(name==mechanism))
            if mechanism=="header":
                self.assertTrue(all(d["passed"] for d in out))
            if mechanism=="listing":
                self.assertEqual(terms["reverse_list"],1.)
                self.assertEqual(terms["reverse_header"],0.)

    def test_code_transfer(self):
        from semanticpair.extract import responses,question_effects
        from semanticpair.design import WORDS,CODES,blind_order
        self.assertEqual(blind_order(("x","y")),-blind_order(("y","x")))
        labels = {"Left":1,"Right":2}
        for order in (1,-1):
            for sign in (1,-1):
                data = []
                for i,o in enumerate((order,-order)):
                    obs = {}
                    for c,w in product(CODES,WORDS):
                        direction = 1 if w in ("defective","red") else -1
                        strength = 1 if w in COLOUR else 2
                        h = (1 if c==CODES[0] else -1)
                        value = o*direction*sign*h*strength
                        logits = np.array([value/2,-value/2])
                        norm = np.log(np.exp(logits).sum())
                        obs[w+"."+c] = dict(logits=logits.tolist(),gap=value,logsum=norm,logprob=(logits-norm).tolist(),
                                first=int(value<0)+1,top=[int(value<0)+1])
                    data.append(dict(obs=obs,order=o,primary=(i==0)))
                y=responses(data,labels)
                effect=question_effects(y)
                self.assertEqual(y["normal"]["single"],-2*sign)
                self.assertEqual(y["normal"]["unanimous"],-sign)
                self.assertEqual(y["normal"]["free"],-sign)
                self.assertEqual(effect["quality.balanced"],2*sign)
                self.assertEqual(effect["colour.swap.joint"],sign)
                self.assertEqual(effect["colour.recode"],sign)
                self.assertEqual(effect["quality.single.common"],0)


    def test_injection_vs_visibility(self):
        from semanticpair.visibility_score import LOCS,summarize,R
        from semanticpair.design import WORDS,SHADES
        from semanticpair.extract import question_effects
        rows=[]
        for j,loc,shade in product((0,1),LOCS,SHADES):
            s=1 if shade!="minus" else -1
            # The first item has distinct question effects. Second uses colour for all judgements.
            g=1 if loc=="hot" and not j else s
            r=dict(product="bottle_cap",j=j,loc=loc,shade=shade,order=1,rb=2*s,dr=s,db=-s)
            for name in ("b16.window","b20.window","b16.image","b20.image","lm.image"):
                r[name]=1
            ans={}
            for w,y in zip(WORDS,(s,-s,g,-g)):
                a={k:y for k in (*R,"free","unanimous")}
                a["mass"]=.99
                ans[w]=a
                r.update({w+"."+k:x for k,x in a.items()})
            rows.append(r | question_effects(ans))
        results={}
        summarize(rows,"visible","all",results)
        for d in results["joint"]:
            self.assertEqual(d["opposite"],2)
            self.assertEqual(d["tints"],2)
            self.assertEqual(d["all_tints"],int(d["loc"]=="hot"))
        for d in results["tint"]:
            if d["arm"]=="quality.balanced":
                self.assertEqual(d["plus_minus"],2-int(d["loc"]=="hot"))

    def test_proposals(self):
        from semanticpair.choice import CENTRES,candidates,gaps,pick
        rng=np.random.default_rng(124)
        for x in [np.zeros(196),*rng.random((12,196),dtype=np.float32)]:
            win=candidates(x)
            self.assertEqual(win[0].tolist(),CENTRES[x[CENTRES].astype(float).sum(-1).argmax()].tolist())
            self.assertFalse(set(win[0])&set(win[1]))
            self.assertEqual(pick(gaps(x,win)["mean"]),0)
            for w in CENTRES:
                if not set(win[0])&set(w):
                    self.assertGreaterEqual(x[win[1]].astype(float).sum(),x[w].astype(float).sum())

    def test_retention(self):
        from semanticpair.choice import pick,decode,WORDS,CODES
        for o in (1,-1):
            answers={}
            for i in (o,-o):
                r={}
                for w,c in product(WORDS,CODES):
                    gap=i*(1 if c==CODES[0] else -1)*(1 if w=="normal" else -1)
                    r[w+"."+c]=dict(logits=[gap,0],gap=gap,first=1 if gap>0 else 2)
                answers[i]=r
            scores=decode(answers,o,{"Left":1,"Right":2})
            self.assertTrue(all(pick(v)==1 for v in scores.values()))
            self.assertEqual(pick(0.),0)

    def test_gain_loss(self):
        from semanticpair.score_choice import reduce,MAIN
        rows=[]
        for i,(a,b) in enumerate(((1,0),(1,1),(0,0),(0,1),(0,1))):
            for arm in ("first","b20.top2",MAIN,"defective.swap","quality.single"):
                second=int(arm!="first")
                h=b if second else a
                rows.append(dict(arm=arm,label=1,product="tape",h0=a,h1=b,id=i,hit=h,covered=h,
                    weak=0,close=1,disagree=0,order=1,hard=(a^b),tiny=1,tie=0,other=.2,changed=second))
        panel,_=reduce(rows)
        x=next(r for r in panel if r["scope"]=="all" and r["product"]=="all" and r["arm"]==MAIN)
        self.assertEqual((x["hit"],x["gain"],x["lost"],x["delta"]),(3,2,1,1))

    def test_subgrid_boxes(self):
        from semanticpair.box import center,boxes,SHAPES,axis,free,evaluate
        from semanticpair.choice import CENTRES
        rng=np.random.default_rng(345)
        h=rng.random((14,14))
        for k in CENTRES:
            for mode in (False,True):
                rect,_=boxes(center(k,h.flatten(),mode))
                self.assertEqual(rect.min()>=0,True)
                self.assertTrue(np.all((rect[:,2]-rect[:,0])*(rect[:,3]-rect[:,1])==21316))
                np.testing.assert_allclose(evaluate(np.ones_like(h),rect),21316*196)
        rect,best=free(h)
        vals=[]
        for a,b in SHAPES:
            y,x=[np.arange(1024-k+1) for k in (a,b)]
            brute=axis(y,y+a)@h@axis(x,x+b).T
            vals.append(brute.max())
        self.assertEqual(best,int(np.argmax(vals)))
        np.testing.assert_allclose(evaluate(h,rect),vals,rtol=1.e-13)

    def test_box_coverage(self):
        from semanticpair.score_box import touch
        xy=(np.array([0,145,146,1023]),np.array([0,145,146,1023]))
        rect=np.array([[[0,0,146,146],[146,146,292,292]],[[878,878,1024,1024],[1,2,3,4]]])
        np.testing.assert_array_equal(touch(xy,rect),[[2,1],[1,0]])

    def test_permutation(self):
        from semanticpair.cross_box_score import draw,permutation,R
        k=np.array([1,2,0,2,1,1])
        p=np.array(["tape","tape","tape","end_cap","end_cap","end_cap"])
        x=permutation(k,p,True,22)
        self.assertEqual(x.shape,(R,len(k)))
        self.assertTrue((x[:,2]==0).all())
        self.assertTrue((x[:,:3].sum(1)==3).all())
        self.assertTrue((x[:,3:].sum(1)==4).all())
        y=np.arange(len(k)*7).reshape(len(k),7)
        ids=np.array([1,4])
        d=draw(y,x,ids,3)
        for i in (0,100,R-1):
            for j,s in enumerate(ids):
                self.assertEqual(d[i,j],y[s,3+x[i,s]])

    def test_plateaus(self):
        from semanticpair.area import maxima,shapes
        from semanticpair.box import axis
        z=np.zeros((14,14))
        z[4,6]=1
        z[4,7]=.35
        centre=np.array([4.5,6.5])*1024/14
        for s in (50,72,100,146,200):
            for h,w in shapes(s):
                r,t,n,v=maxima(z,h,w,centre)
                y,x=[np.arange(1024-k+1) for k in (h,w)]
                brute=axis(y,y+h)@z@axis(x,x+w).T
                hits=brute>=brute.max()*(1-1.e-12)
                self.assertEqual(int(hits.sum()),n)
                self.assertTrue(hits[r[0],r[1]] and hits[t[0],t[1]])
                a,b=np.where(hits)
                self.assertAlmostEqual(((a+h/2-centre[0])**2+(b+w/2-centre[1])**2).min(),
                      (t[0]+h/2-centre[0])**2+(t[1]+w/2-centre[1])**2)

    def test_geometric_decomposition(self):
        from semanticpair.offset_score import geometry
        # Centroid shift only. Then centred elongation only.
        q=geometry((np.array([50]),np.array([90])),[40,10,61,91])
        self.assertAlmostEqual(q["offset_part"],1)
        self.assertAlmostEqual(q["shape_part"],0)
        r=geometry((np.array([50,50]),np.array([10,90])),[40,10,61,91])
        self.assertAlmostEqual(r["offset_part"],0)
        self.assertAlmostEqual(r["shape_part"],1)

    def test_general_integrals(self):
        from semanticpair.dino_box import optimal,axis,integrate,paired,peak_menu,points
        from semanticpair.area import shapes
        rng=np.random.default_rng(16)
        for g,s in ((14,100),(24,146),(28,46),(42,100),(56,146)):
            x=rng.random((g,g))
            rect,k,_=optimal(x,s)
            expected=[]
            for h,w in shapes(s):
                a,b=np.arange(1024-h+1),np.arange(1024-w+1)
                expected.append((axis(g,a,a+h)@x@axis(g,b,b+w).T).max())
            np.testing.assert_allclose(integrate(x,rect),expected,rtol=1.e-13)
            self.assertEqual(k,np.argmax(expected))
            p=points(paired(x),g)
            self.assertGreater(np.linalg.norm(p[0]-p[1]),32)
            peak,mid,i,fit=peak_menu(p,s)
            self.assertEqual(fit,((p>=mid[i,:2])&(p<mid[i,2:])).all())


class TestCert(unittest.TestCase):
    def test_cert(self):
        from semanticpair.cert import BASE,N,SIDE,oracle
        from semanticpair.dino_box import optimal,mass
        rng=np.random.default_rng(19)
        for d in (np.zeros((N,N)),np.ones((N,N)),rng.integers(0,4,size=(N,N)),rng.random((N,N))):
            x=d.astype(np.float32)
            u=x+rng.random(x.shape)*.05
            rect,k,_=optimal(mass(x),SIDE)
            for mode in BASE:
                v=oracle(x,u,mode,.45)
                self.assertGreaterEqual(v["need"],2)
                if mode=="median":
                    self.assertEqual(rect[k].tolist(),v["rect"])

    @staticmethod
    def data(d,u):
        import torch
        from semanticpair.cert_runtime import ROWS
        row=np.argsort(ROWS[len(d)])
        class Indexed:
            # Recover permuted indices from normalized synthetic query rows.
            def __init__(self):
                self.v=torch.tensor(d.ravel()[row])
                self.u=torch.tensor(u.ravel()[row])
            def bound(self,q,t):
                return self.u
            def whole(self,q):
                return self.v[(q[:,0]/q[:,1]).round().long()]
        x=torch.zeros((d.size,384))
        x[:,0]=torch.arange(d.size)
        x[:,1]=1
        return Indexed(),x

    def test_schedule(self):
        from semanticpair.cert_runtime import ARMS,run,query
        from semanticpair.cert import readout
        rng=np.random.default_rng(89)
        for n in (24,56):
            for d in (np.zeros((n,n)),rng.integers(0,6,(n,n)),rng.random((n,n))):
                d=d.astype(np.float32)
                for delta in (0.,.08,2.):
                    b,x=self.data(d,d+rng.random(d.shape)*delta)
                    for arm,cut in product(ARMS,(-1.,9.)):
                        z,steps,y,u=run(b,x,arm,cut)
                        mode=arm.split(".")[1]
                        expected=query(d) if mode=="pair" or arm.startswith("alarm.") and query(d)["score"]<=cut else readout(d,mode,None)
                        self.assertEqual(z,expected)
                        self.assertEqual(sum(steps),np.isfinite(y).sum())
                        self.assertTrue(np.array_equal(y[np.isfinite(y)],d[np.isfinite(y)]))
                        if n==24:
                            self.assertNotIn(128,steps)

    def test_disappearing_second(self):
        from semanticpair.cert_runtime import run,query
        # The true peak is between two provisional peaks that were far from each other.
        d=np.zeros((56,56),np.float32)
        d[0,:4]=[.85,.9,.8,.65]
        u=d.copy()
        u[0,::2]=1.
        u[1,:36]=1.
        u[2:5,:]=.82
        u[5:7,:]=.71
        z,steps,y,_=run(*self.data(d,u),"exact.pair",0)
        self.assertEqual(z,query(d))
        self.assertEqual(z["positions"],[1,3])
        self.assertGreaterEqual(len(steps),3)

    def test_reflected_order(self):
        from semanticpair.cert_ties import record,mirror,FLIPS
        from semanticpair.dino_box import anchor
        for n in (24,56):
            for length in (50,100,200):
                ix,_=anchor(n,length)
                self.assertEqual((1024-length-ix[::-1]).tolist(),ix.tolist())
            d=np.zeros((n,n),np.float32)
            d[9,9]=1.
            result=record(d,d)
            pool=np.array(result["ties"])
            self.assertGreater(len(pool),1)
            for name,flip in FLIPS.items():
                self.assertTrue(np.array_equal(mirror(mirror(pool,flip),flip),pool))
                self.assertTrue(result["mirrors"][name]["set_match"])


class TestReview(unittest.TestCase):
    def test_pixel_integrals(self):
        from semanticpair.review import pixel_weights,best,AREAS
        for n in (20,56):
            z=np.random.default_rng(1516).random((n,n))
            for area in AREAS:
                b,total=best(z,area)
                y,x,h,w=b
                ids=np.ravel(1024*np.arange(y,h)[:,None]+np.arange(x,w)[None,:])
                self.assertEqual(len(ids),area)
                np.testing.assert_allclose(pixel_weights(z,ids).sum(),total,rtol=1.e-12)

    def test_crossing_grids(self):
        from semanticpair.review_mix import A,order,center,d2,combine
        # Independent full-frame lexicographic search, corners and a near overlap.
        ids=np.arange(1024**2,dtype=np.int64)
        for i,j in ((0,0),(275,300), (299*300+1,839*840+1),(30100,490000)):
            a,b=center(i,300),center(j,840)
            seq,geo=combine((a,order(i,300)),(b,order(j,840)))
            brute=np.argsort(np.minimum(d2(ids,a),d2(ids,b)),kind="stable")[:A]
            np.testing.assert_array_equal(seq["nearest"],brute)
            for v in seq.values():
                self.assertEqual(len(np.unique(v)),A)

    def test_shared_maxima(self):
        import itertools
        from semanticpair.fair_score import joint
        x=np.array([3,4,4,1,1,2,2])
        y=np.array([0,1,2,3,4,5,6])
        for v in (y,y[::-1],x,x[::-1]):
            for m in (1,3,7):
                j=joint(x,v,m)
                brute=np.zeros_like(j)
                for ix in itertools.combinations(range(len(x)),m):
                    a,b=(max(np.argsort(np.argsort(u,kind="stable"))[list(ix)]) for u in (x,v))
                    brute[a-m+1,b-m+1]+=1
                np.testing.assert_array_equal(j,brute/brute.sum())

    def test_sparse_neighborhoods(self):
        from semanticpair.fair_cache import sites
        for n in (20,42,56):
            q=np.array([0,1,n//2*n+n//2,n*n-1])
            a=sites(np.column_stack((q,q+1)),n)
            for i,center in enumerate(q):
                for pos,step in ((2,1),(10,round(n/20))):
                    vals=set(a[i,pos:pos+8])-{center}
                    rows,cols=divmod(center,n)
                    target={n*y+x for y in (rows-step,rows,rows+step)
                            for x in (cols-step,cols,cols+step) if 0<=x<n and 0<=y<n}
                    self.assertEqual(vals,target-{center})
