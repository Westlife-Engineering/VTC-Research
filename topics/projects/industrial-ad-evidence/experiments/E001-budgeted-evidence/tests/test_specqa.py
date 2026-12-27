from specqa.design import BITS,CASES,K,LAYOUTS,QUESTIONS,targets,parse


def test_factorial():
    words=("739","729")
    oracle={case:targets(*case,words) for case in CASES}
    assert len(oracle)==16 and len(set(QUESTIONS))==8
    assert sum(t[0]!=t[2] for t in oracle.values())==8
    for member in range(2):
        for v in range(4):
            for q in range(4):
                assert sum(t[q]=="Yes" for c,t in oracle.items() if c[member]==v)==2
        for case,t in oracle.items():
            for side in (0,1):
                z=list(case)
                z[member]^=2>>side
                u=oracle[tuple(z)]
                assert sum(x!=y for x,y in zip(t,u))==3
                assert t[side*2]!=u[side*2] and t[2-2*side]==u[2-2*side]
                assert t[4+member*2+side]!=u[4+member*2+side]
    assert len(LAYOUTS)==len(set(LAYOUTS))==11
    assert K["R"]==K["F"]==4*K["M"]


def test_contract():
    a=lambda t:dict(stop="eos",raw=t)
    assert parse(a("yes."))=="Yes" and not parse(a("yes."),strict=True)
    assert parse(a("NO"))=="No"
    for s in ("No,","No..","Yes No","No because","Yes!"):
        assert not parse(a(s))
    assert not parse(dict(stop="cap",raw="No"))
    assert parse(a("039"),True)=="039"
    assert not parse(a("039."),True)


def test_edges():
    from specqa.score import evaluate,switches,location
    def answer(s):
        return dict(stop="eos",raw=s,tokens=[1 if s=="Yes" else 2],scores=[s=="Yes",s=="No"])
    cases={}
    for case in CASES:
        t=targets(*case,("234","235"))
        z=evaluate(dict(product="x",arm="FF",gold_codes=t[4:]),[answer(w) for w in t],t,[1,2])
        assert z[0]["all4"]==z[0]["external"]==z[0]["copy4"]==1
        cases[case]=z
    assert all(r["up"]==r["both"]==r["complete"]==1 and r["dd"]==4 for r in location(cases))
    edges=switches(cases)
    assert all(e["right_flip"]==e["up"]==e["strong"]==e["correct_copy_flip"]==1 for e in edges)
    assert not any(e["irrelevant_flip"] or e["noise"] for e in edges)
    z=evaluate({},[answer(s) for s in t[:4]+("987",)*4],t,[1,2])
    assert z[0]["external"]==z[0]["cancellation"]==1


def test_parts():
    import torch
    from specqa.parts import coverage,hybrid,LAYOUTS
    assert len(LAYOUTS)==len(set(LAYOUTS))==26
    ix=torch.arange(196)
    v=torch.ones(196,2)
    for y in (5,7,9):
        groups=coverage([(3,y),(11,y)])
        data,d=hybrid(dict(variants={"F":(v,ix),"R":(v*0,ix)}),groups)
        assert len(groups["C"])==2 and len(groups["B"])==47
        assert set(groups["C"]).isdisjoint(groups["A"])
        assert d==[8.]*49
        assert torch.equal(data["C"][0]+data["B"][0],v)
        assert torch.equal(data["L"][0]+data["U"][0],data["C"][0])


def test_interaction():
    from specqa.part_score import interaction,DIFF
    fake={(p,i):{a:{k:(a[0]==a[1]) for k in DIFF} for a in ("RR","RF","FR","FF")}
          for p in range(6) for i in range(4)}
    z=list(interaction(fake,"R","F"))
    assert all(r["delta"]==(1 if r["key"]=="pass_bias" else 24) for r in z)
    assert all(r["exact"]==0 and r["pos"]==6 for r in z)
