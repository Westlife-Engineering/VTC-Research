"""Exercise answer-order handling and image-pair sampling without vision tensors."""
import numpy as np

from amend.design import LETTERS, desired, index, spec
from queryfields.design import KEYS
from queryfields.measure import analyze, letter, pair_index, pair_stats, sampling, rank_draw


def sample(code, suffix=""):
    z = {}
    for k in KEYS:
        i = index(k,desired(k,code))
        z[k] = dict(raw=LETTERS[i]+suffix,stop="eos",scores=[int(j==i) for j in range(4)])
    return z


def test_direction():
    t = np.repeat(np.arange(4),3)
    d = analyze([sample(w) for w in t],t)
    for k,truth in d["truth"].items():
        assert np.array_equal(d["pred"]["bare"][k],truth)
        assert np.array_equal(d["first"][k],truth)
    for task,b in (("kind",2),("where",1),("joint",2),("joint",1)):
        i,j = pair_index(["one"]*12,t,b)
        h,v = pair_stats(d,task,i,j)
        assert h["pairs"]==18 and h["n"]==36 and h["bare_both_orders"]==18
        assert h["rank"]==h["gap"]==1 and np.all(v==1)


def test_period_is_adjacent():
    for raw,stop,n in (("A.","eos",0),(" A. ","eos",0),("A .","eos",-1),("A..","eos",-1),
                       ("A.","cap",-1),("A is right","eos",-1),("C.","eos",-1),("a.","eos",-1)):
        a = dict(raw=raw,stop=stop)
        assert letter("kind0",a,True)==n and letter("kind0",a,False)==-1
        assert a["raw"]==raw
    codes = np.arange(4)
    d = analyze([sample(w,".") for w in codes],codes)
    for k in d["truth"]:
        assert (d["pred"]["bare"][k]==-1).all()
        assert np.array_equal(d["pred"]["period"][k],d["truth"][k])


def test_blind_and_ties():
    t = np.repeat(np.arange(4),3)
    x = [sample(1)]*12
    d = analyze(x,t)
    i,j = pair_index(["one"]*12,t,2)
    h,_ = pair_stats(d,"joint",i,j)
    assert h["bare_both"]==0 and h["rank"]==.5 and h["ties"]==36
    for k in KEYS:
        x[0][k]["scores"]=[0]*4
    d = analyze(x,t)
    assert (d["first"]["kind"]==-1).all() and (d["first"]["fields"]==-1).all()


def test_resample_images():
    idx = sampling(nprod=2,reps=20)
    t = np.tile(np.repeat(np.arange(4),3),2)
    cats = np.repeat(["x","y"],12)
    i,j = pair_index(cats,t,1)
    assert len(i)==36
    assert (cats[idx]==cats).all() and (t[idx]==t).all()
    f = lambda a,b: ((a%3)*4+(b%3))/10
    z = rank_draw(f(i,j),i,j,idx)
    assert np.allclose(z,[np.mean(f(u[i],u[j])) for u in idx])


def test_unavailable_letters_and_order():
    codes = np.array([0,3])
    answers = [sample(int(t)) for t in codes]
    answers[0]["kind0"] = dict(raw="D",stop="eos",scores=[1,0,100,101])
    answers[1]["joint1"] = dict(raw="D",stop="cap",scores=[0,0,0,1])
    d = analyze(answers,codes)
    assert d["first"]["kind"][0,0]==0
    assert d["first"]["joint"][1,1]==0
    for m in ("bare","period"):
        v = d["pred"][m]
        assert v["fields"][0,0]==-1 and v["fields"][1,1]==3
        assert v["joint_kind"][1,1]==v["joint_where"][1,1]==-1
