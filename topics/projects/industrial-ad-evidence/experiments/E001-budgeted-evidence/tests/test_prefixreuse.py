"""Pure synthetic prompts and DynamicCache ownership."""
import unittest
from types import SimpleNamespace
import torch
from transformers import DynamicCache
from engine import Engine,IMAGE_TOKEN
from prefixreuse.segments import partition,patch,QUESTION
from prefixreuse.boundaries import tail_count,bind,take,hybrid
from prefixreuse.kvcore import confirm,fingerprint,leading,suffix


def sample(pre=7,tail=4):
    ids=torch.tensor([[11]*(pre-1)+[151652]+[IMAGE_TOKEN]*196+[151653]+[29]*(tail-1)])
    n=ids.shape[-1]
    pos=torch.arange(n,dtype=torch.long)[None,None].expand(3,1,-1).clone()
    loc=torch.arange(196)
    pos[0,0,pre:pre+196]=pre
    pos[1,0,pre:pre+196]=pre+loc//14
    pos[2,0,pre:pre+196]=pre+loc%14
    pos[:,:,pre+196:]-=182
    return dict(prefix=pre,n=196,text=pre+tail,mask=torch.ones_like(ids),ids=ids,pos=pos,
                before=torch.ones((1,pre,8)).half(),after=torch.ones((1,tail,8)).half()*2)


class TestPrefixReuse(unittest.TestCase):
    def setUp(self):
        self.e=SimpleNamespace(device=torch.device("cpu"),width=8)
        self.e.assemble=lambda *args:Engine.assemble(self.e,*args)

    def test_position_preservation(self):
        # Nonuniform, noncontiguous selections cannot share compressed coordinate numbering.
        stub=sample(tail=1)
        for tail in (1,63):
            t=sample(tail=tail)
            t["after"].add_(3)
            for ix in (torch.arange(196),torch.arange(1,196,4)):
                v=torch.arange(len(ix)*8).reshape(len(ix),8).half()
                out=confirm(self.e,stub,t,v,ix)
                self.assertEqual(out["prefix"],7+len(ix))
                self.assertEqual(out["tail"],tail)
                self.assertTrue(torch.equal(leading(stub,v,ix)["inputs_embeds"][:,7:],v[None]))
                self.assertTrue(torch.equal(suffix(t,len(ix))["position_ids"],t["pos"][:,:,203:]))

    def test_three_boundaries(self):
        t=sample(tail=57)
        loc=torch.tensor([0,3,9,55,191])
        v=torch.randn((5,8),dtype=torch.float16)
        whole=self.e.assemble(t,v,loc)
        for stage,n in zip("ABC",(0,1,56),strict=True):
            self.assertEqual(tail_count(t,stage),n)
            first=bind(t,v,loc,n)
            size=7+len(loc)+n
            self.assertTrue(torch.equal(whole["inputs_embeds"][:,:size],first["inputs_embeds"]))
            self.assertTrue(torch.equal(whole["attention_mask"][:,:size],first["attention_mask"]))
            self.assertTrue(torch.equal(whole["position_ids"][:,:,:size],first["position_ids"]))

    def test_crop_and_swaps(self):
        loc=torch.arange(3,196,4)
        for extra in (0,1,55):
            length=7+196+extra
            whole=torch.arange(2*length*4).reshape(1,2,length,4)
            dense=((whole,-whole),(whole+1,whole+2))
            crop=take(dense,7,loc,extra)
            ids=list(range(7))+[7+int(j) for j in loc]+list(range(203,length))
            for kv,xy in zip(dense,crop,strict=True):
                for k,x in zip(kv,xy,strict=True):
                    self.assertTrue(torch.equal(k[:,:,ids],x))
                    self.assertNotEqual(k.data_ptr(),x.data_ptr())
            low=tuple(tuple(torch.zeros_like(z) for z in kv) for kv in crop)
            high=hybrid(low,crop,49+extra)
            null=hybrid(crop,low,49+extra)
            self.assertTrue(torch.equal(high[1][0]+null[1][0],crop[1][0]))
            self.assertFalse(torch.any(high[1][0][:,:,:7]))
            self.assertFalse(torch.any(null[1][0][:,:,7:]))
            if extra:
                text=hybrid(low,high,extra)
                image=hybrid(high,low,extra)
                for h,u,v in zip(high,text,image,strict=True):
                    self.assertTrue(torch.equal(h[1],u[1]+v[1]))
                    self.assertFalse(torch.any(u[1][:,:,:-extra]))
                    self.assertFalse(torch.any(v[1][:,:,-extra]))
            else:
                with self.assertRaises(AssertionError):
                    hybrid(low,high,0)

    def test_token_boundaries(self):
        enc=SimpleNamespace(encode=lambda x,add_special_tokens: list(map(ord,x)))
        body="Question: abc? \nA. AB\nB. XY\n"
        begin="<|vision_end|>"+QUESTION
        seq=[0]*203+list(map(ord,begin+body))+[151645,44,55,66,77]
        t=dict(ids=torch.tensor([seq]),prefix=7)
        q=dict(prompt=body,options=["AB","XY"])
        ends=partition(enc,t,q)
        self.assertEqual(ends,dict(U=len(begin+"Question:"),S=len(begin+"Question: abc? \n"),
                                   O=len(begin+body),T=len(begin+body)+4))
        t["ids"][0,203+ends["S"]-2]+=1
        with self.assertRaises(AssertionError):
            partition(enc,t,q)

    def test_segment_exchange_is_local(self):
        v=torch.arange(2*35*4).view(1,2,35,4).half()
        a=((v,v+9),(v+3,v+4))
        b=tuple(tuple(-t for t in kv) for kv in a)
        before=(fingerprint(a),fingerprint(b))
        for start,end in ((7,16),(16,22),(22,31),(31,35)):
            swapped=patch(a,b,start,end)
            restored=patch(swapped,a,start,end)
            self.assertEqual(fingerprint(restored),before[0])
            self.assertEqual(fingerprint(patch(a,a,start,end)),before[0])
            for u,s,z in zip(a,b,swapped,strict=True):
                for x,y,t in zip(u,s,z,strict=True):
                    self.assertTrue(torch.equal(t[:,:,start:end],y[:,:,start:end]))
                    self.assertTrue(torch.equal(t[:,:,:start],x[:,:,:start]))
                    self.assertTrue(torch.equal(t[:,:,end:],x[:,:,end:]))
                    self.assertNotIn(t.data_ptr(),(x.data_ptr(),y.data_ptr()))
        self.assertEqual((fingerprint(a),fingerprint(b)),before)

    def test_prefix_change_rejected(self):
        a,b=sample(),sample()
        b["ids"][0,2]+=1
        with self.assertRaises(AssertionError):
            confirm(self.e,a,b,torch.ones(49,8).half(),torch.arange(49))

    def test_two_readers_share_only_initial_state(self):
        def build(n,s):
            return torch.full((1,2,n,16),s).half()
        source=tuple((build(7,i),build(7,-i)) for i in range(3))
        old=fingerprint(source)
        for code in (1,2):
            view=DynamicCache.from_legacy_cache(source)
            self.assertEqual(view.get_seq_length(),7)
            for i,(k,v) in enumerate(source):
                self.assertEqual(k.data_ptr(),view[i][0].data_ptr())
                p,q=view.update(build(code,4),build(code,5),i)
                self.assertNotEqual(p.data_ptr(),k.data_ptr())
                self.assertTrue(torch.equal(p[:,:,:7],k) and torch.equal(q[:,:,:7],v))
            self.assertEqual(view.get_seq_length(),7+code)
            self.assertEqual(fingerprint(source),old)


if __name__=="__main__":
    unittest.main()
