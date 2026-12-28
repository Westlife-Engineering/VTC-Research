import unittest
from types import SimpleNamespace
from pathlib import Path
import torch
from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration as Qwen

from lt.bridge import DESIGNS, verify_prompt, intervene
from lt.host import Text, Host, Adapter
from lt.locks import MODEL
from lt.learn import inputs
from lt.routes import Routes


def pair():
    def source():
        return dict(hw=(16,16), z=torch.randn(256,3584).bfloat16(), h16=torch.randn(256,4,32).bfloat16())
    return Routes(source(),[source()])


@unittest.skipUnless((Path(MODEL)/'tokenizer.json').is_file(),'needs pinned local tokenizer')
class Bridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(391)
        proc=AutoProcessor.from_pretrained(MODEL, local_files_only=True, use_fast=False)
        cfg=AutoConfig.from_pretrained(MODEL, local_files_only=True)
        emb=torch.randn(257,3584).bfloat16()
        fake=SimpleNamespace(config=cfg,get_input_embeddings=lambda:lambda ids:emb[ids%257])
        fake.get_rope_index=lambda *a,**kw:Qwen.get_rope_index(fake,*a,**kw)
        cls.host=SimpleNamespace(text=Text(proc,fake,448),device='cpu',n=256,model=fake)
        cls.pair=pair()

    @torch.no_grad()
    def test_actual_processor_and_positions(self):
        cfg=dict(action='eval',slots=[0],ref_k=[16])
        query=Adapter('m512')
        torch.nn.init.normal_(query.up.weight,std=.01)
        for n in (2,5,9):
            q=dict(prompt=f'Test question with {n} answers?', letters=list('ABCDEFGHI'[:n]))
            p1,p2=[Host.pack(self.host,inputs(self.pair,'format_wide_fine_'+j,64,cfg),q,query) for j in ('1','2')]
            hashes=set()
            for name in DESIGNS:
                (z,p,opts,spans),meta=intervene(p2,name,verify_prompt(self.host,q))
                self.assertEqual(len(z),len(p1[0])+meta['added_vs_one'])
                self.assertEqual(opts,p1[2])
                a,b=spans[-1]
                i,j=p1[-1][-1]
                self.assertTrue(torch.equal(p[:,a:b]-meta['shift_vs_one'],p1[1][:,i:j]))
                self.assertTrue(torch.equal(z[a:],p1[0][i:]))
                hashes.add((meta['query_sha256'],meta['reference_sha256']))
                if name in ('one','two'):
                    base=p1 if name=='one' else p2
                    self.assertTrue(torch.equal(z,base[0]))
                    self.assertTrue(torch.equal(p,base[1]))
            self.assertEqual(len(hashes),1)

    def test_reject_unknown(self):
        with self.assertRaises(ValueError):
            intervene((None,None,None,[(0,8),(16,24),(32,96)]),'new',0)

    @torch.no_grad()
    def test_prefix_coordinates(self):
        from lt import prefix_distance as dist
        cfg=dict(action='eval',slots=[0],ref_k=[16])
        q=dict(prompt='Is a defect visible?',letters=['A','B'])
        dist.check_template(self.host.text,q)
        p1,p2=[Host.pack(self.host,inputs(self.pair,'format_wide_fine_'+j,64,cfg),q) for j in ('1','2')]
        old=p1[1].clone()
        offsets={}
        for pol in dist.PLANS:
            (z,p,o,v),meta=dist.intervene(p1,pol)
            self.assertIs(z,p1[0])
            self.assertTrue(torch.equal(old,p1[1]))
            self.assertEqual(v,p1[-1])
            self.assertEqual(o,p1[2])
            offsets[pol]=p-old
            self.assertTrue(torch.equal(p[:,:meta['start']], old[:,:meta['start']]))
        self.assertTrue(offsets['global'].eq(2).all())
        self.assertTrue(offsets['original'].eq(0).all())
        self.assertTrue(torch.equal(offsets['time']+offsets['plane'],offsets['gap']))
        self.assertTrue(torch.equal(offsets['height']+offsets['width'],offsets['plane']))
        for oldpol,newpol in [('one','original'),('headgap','gap')]:
            v=intervene(p2,oldpol,verify_prompt(self.host,q))[0]
            self.assertTrue(torch.equal(v[0],p1[0]))
            self.assertTrue(torch.equal(v[1],old+offsets[newpol]))
        with self.assertRaises(ValueError):
            dist.intervene(p1,'invalid')
