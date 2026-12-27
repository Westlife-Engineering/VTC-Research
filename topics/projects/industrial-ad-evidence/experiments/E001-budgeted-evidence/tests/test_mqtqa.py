from mqtqa.measure import change,order,outcome
from slotqa.measure import KEYS,evaluate,gold
from slotqa.design import STATES,WORDS


def gold_answer(s):
    ans={}
    for k,c in gold(s).items():
        if k=="reverse":
            c="EDCBA"["ABCDE".index(c)]
        ans[k]=dict(raw=c,stop="eos",teacher=False,first=0,scores=[
            int(ch==c) if ch in KEYS[k] else None for ch in WORDS])
    return ans


def test_direction():
    cases=[]
    for s in STATES:
        a=gold_answer(s)
        assert all(r["cand"]==r["correct"]==r["parsed"]==1 for r in outcome(a,s).values())
        result=evaluate(a,s,{})
        assert result[2]["both_actions"]==result[2]["fields"]==1
        cases.append(dict(answer=a,flags=result[2],slots=s,color="red"))
    assert all(r["wins"]==r["n"]==r["both_correct"] and r["delta"]>0 for r in order(cases,"mock"))


def test_lexical():
    a=gold_answer("FT")
    a["upper"]["raw"]="F."
    a["count"]["raw"]="2 more"
    v=outcome(a,"FT")
    assert v["upper"]["soft"]==1 and v["upper"]["correct"]==v["count"]["soft"]==0
    assert change([1,1,0,0],[0,1,0,1])==dict(gain=1,lost=1,same_right=1,same_wrong=1)


def test_coupled():
    from mqtqa.measure import coupled
    def make(x):
        return [dict(ticket=i,slots=t,flags=dict(count=v,fields=w))
                for i,(t,v,w) in enumerate(x)]
    a=make([("FT",0,1),("FT",0,1),("TF",0,0)])
    b=make([("FT",1,0),("FT",0,1),("TF",1,1)])
    x={(r["delta_source"],r["delta_target"]):r for r in coupled(a,b,"fields")}
    assert sum(r["n"] for r in x.values())==sum(r["within_state_expected"] for r in x.values())==3
    assert x[(1,-1)]["n"]==1 and x[(1,-1)]["within_state_expected"]==.5
    assert x[(1,1)]["n"]==x[(1,1)]["within_state_expected"]==1


def test_rankchanges():
    from mqtqa.measure import rankchanges
    u=[dict(answer=gold_answer(t),slots=t,color="Y") for t in STATES]
    ties=[dict(z,answer=gold_answer("FT")) for z in u]
    assert all(x["before"]==x["loss"]==0.5 and x["gain"]==0 for x in
               rankchanges(ties,[dict(z,answer=gold_answer({"FT":"TF","TF":"FT",
               "ET":"FE","FE":"ET","EE":"EE"}[z["slots"]])) for z in u]))
    assert all(x["after"]==1 and x["gain"]==.5 and x["loss"]==0 for x in rankchanges(ties,u))
