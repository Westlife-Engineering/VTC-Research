import numpy as np
from pointqa.rules import parse,scale,grade,null


def test_point():
    assert parse("[0, 391]\n","eos")== (0,391)
    assert parse("[0, 391]","cap") is None
    for s in ("[-1,3]","[0,392]","[0.1,2]","[1,2][3,4]","[1,2,3]","[1,true]","{\"x\":2}","[[1,2]]","[2,2] 3"):
        for loose in (True,False):
            assert parse(s,"eos",loose) is None
    for s in ("(3, 7)","Here [3,7].","\x60\x60\x60json\n[3,7]\n\x60\x60\x60"):
        assert parse(s,"eos") is None and parse(s,"eos",True)==(3,7)
    assert scale((391,0))==(391.5/392,.5/392)
    b=[(0.,0.,.25,.25),(.75,.75,1.,1.)]
    assert grade((.25,0),b)==(0,0.)
    assert grade((.75,.75),b)==(1,0.)
    assert grade((.25,.75),b)==(0,.5)
    assert grade(None,b)==(0,2**.5)
    assert sorted(null(np.eye(4),[0,0,1,1]))==[0.,2.,2.,4.]
    assert list(null(np.eye(4),[0,0,1,1],False))==[0.]


def test_diagnostic():
    from pointqa.rules import diagnostic
    assert diagnostic("[[1, 2]]","eos")==("nested_one",(1,2))
    assert diagnostic("\x60\x60\x60json\n[[1, 2], [1, 2]]\n\x60\x60\x60","eos")==("two_equal",(1,2))
    assert diagnostic("[[1,2],[3,4]]","eos")==("two_distinct",(1,2))
    assert diagnostic("[[1,2],[3,4]]","cap")==("truncated",None)
    assert diagnostic("[[1,2],[3,392]]","eos")==("unresolved",None)


def test_boxes():
    import json
    from pointqa.boxrules import parse_box,fixed,center,area,evaluate
    def text(c):
        return json.dumps([{"label":"defect","bbox_2d":c}])
    for invalid,problem in (([5,2,5,33],"empty"),([0,2,0,1],"reverse"),([0,0,393,2],"range"),
                            ([0.1,0,1,2],"syntax"),([True,1,2,3],"syntax")):
        assert parse_box(text(invalid),"eos")== (problem,None)
    valid=text([0,0,392,392])
    assert parse_box(valid,"cap")==("cap",None)
    assert parse_box("\x60\x60\x60json\n"+valid+"\n\x60\x60\x60","eos")==("ok",(0.,0.,1.,1.))
    assert parse_box(valid[1:-1],"eos")==("schema",None)
    assert parse_box(valid.replace("defect","other"),"eos")==("schema",None)
    assert parse_box(valid+valid,"eos")==("non_json",None)
    assert center(fixed((.5,.5)))==(.5,.5)
    assert abs(area(fixed((.5,.5)))-1/196)<1e-12
    assert evaluate((0.,0.,1.,1.),[(0.,0.,.5,1.),(.75,0.,1.,.75)])==(0,0.,.5,1,1)
    assert evaluate(None,[(0.,0.,.5,1.)])==(0,2**.5,0.,0,0)


def test_drift():
    from pointqa.drift import coefficient,centroid,geometry,expected_shift
    assert np.allclose(centroid([(0,0,.75,1),(.5,0,1,.5)]),(25/56,13/28,.875))
    assert geometry(None,[(0,0,1,1)])[1]==2**.5
    assert geometry((0,0,.5,.5),[(.5,.5,1,1)],7,7)==(1,0.,1.,1,1,0,0)
    assert geometry((0,0,.5,.5),[(0,0,1,1)],-5,0)[-2:]==(1,1)
    x=np.array([-1.,0.,1.])
    assert np.allclose(coefficient(x,x*2+1),(1,2))
    z=dict(hot=[48,42,6,13],coarse=[[0,1,7,8],[2,3,9,10],[14,15,21,22],[16,17,23,24]])
    assert expected_shift(z,np.eye(196)[0])==-1.5
    assert expected_shift(z,np.eye(196)[195])==0.


def test_anchors():
    import torch
    from pointqa.anchor import options
    from reallocateqa.multiread import locations
    v=torch.arange(196).view(-1,1).half()
    layout=locations(list(range(196)))
    a=options(v,v,layout)
    m,j=a["mean"]
    assert m[0].item()==7.5
    assert torch.equal(a["mean.BL"][1],j+14)
    assert torch.equal(a["mean.TR"][1],j+1)
    assert torch.equal(a["mean.BR"][1],j+15)
    assert torch.equal(a["own.BL"][0],a["own.detail"][0])
    assert set((a["own.BL"][1]-a["own.detail"][1]).tolist())=={0,14,42}
    assert torch.equal(a["dup.group"][0],m.repeat_interleave(4,dim=0))
    assert torch.equal(a["dup.group"][1],j.repeat_interleave(4,dim=0))
    r=a["dup.native"][0].reshape(14,14)
    assert torch.equal(r[::2,::2],r[1::2,1::2])
    assert torch.equal(a["dup.native"][0],a["dup.raster"][0])
    assert torch.equal(a["dup.raster"][1].reshape(14,14)[1::2,1::2].flatten(),j)


def test_weight():
    import torch
    from attentionqa.mass import bias
    for name in ("mean","post","visual","both","repeat","discount"):
        k=196 if name in ("repeat","discount") else 49
        pad=torch.ones(1,2+k+4,dtype=torch.int64)
        pad[0,-1]=0
        b=bias(name,2,k,pad,torch.float32)[0,0].exp()
        assert b.triu(1).sum()==0 and b[:,-1].sum()==0
        assert (b[:,0]==1).all()
        assert b[-2,2]==(4 if name in ("post","both") else .25 if name=="discount" else 1)
        if name=="discount":
            for q in range(2,198):
                group=b[q,2:198].reshape(49,4).sum(1)
                assert torch.allclose(group,(torch.arange(49)<=(q-2)//4).float())
        else:
            assert b[k+1,2]==(4 if name in ("visual","both") else 1)


def test_copy_attention():
    """In exact arithmetic discount makes all four causal copies behave like one key."""
    import torch
    from attentionqa.mass import bias
    rng=torch.Generator().manual_seed(492)
    base=torch.randn(54,5,generator=rng,dtype=torch.float64)
    ids=torch.cat((torch.arange(2),torch.arange(2,51).repeat_interleave(4),torch.arange(51,54)))
    def layer(x,mode):
        mask=bias(mode,2,len(x)-5,torch.ones(1,len(x),dtype=torch.long),x.dtype)
        return x+((x@x.T)*.2+mask[0,0]).softmax(-1)@x
    small=layer(base,"mean")
    big=layer(base[ids],"discount")
    assert torch.allclose(big,small[ids],atol=2e-6,rtol=0.)
    assert torch.allclose(layer(big,"discount"),layer(small,"mean")[ids],atol=2e-6,rtol=0.)
    boosted=layer(base,"both")
    copies=layer(base[ids],"repeat")
    assert torch.allclose(copies[-3:],boosted[-3:],atol=2e-6,rtol=0.)
    assert not torch.allclose(copies[2],boosted[2])
    assert not torch.allclose(layer(copies,"repeat")[-3:],layer(boosted,"both")[-3:])
