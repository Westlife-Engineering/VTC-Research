"""CPU-only tests for the fixed-output-length diagnostic."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lt.request_audit import align_answers
from lt.request_fixed import audit, check_positions, prefix, verify


class Fixed(unittest.TestCase):
    def test_first_marker(self):
        for eos in (151645,151643):
            self.assertEqual(prefix([33,eos,34,151645]),[33,eos])
        self.assertEqual(prefix([32]*8),[32]*8)

    def test_all_requests(self):
        base = dict(group_id='g',qid='q',index=5,arm='a',view='v',reference='r',field='f',answer='A',
                    kq=16,kr=16,input_length=67,packed_sha256='abc',layout=[1],positions='p',
                    option_ids=[32,33],options=[1,0],pred='A')
        a = [dict(base,stop='eos',ids=[32,151645],repeat=r) for r in (-1,0,1,2)]
        b = [dict(x,stop='fixed',ids=x['ids']+[151643]*6) for x in reversed(a)]
        self.assertEqual(align_answers(a,b),4)
        for change in (dict(ids=[32,13,151645]+[2]*5),dict(positions='q'),dict(repeat=0)):
            with self.assertRaises(ValueError):
                align_answers(a,[dict(b[0],**change),*b[1:]])

    @patch('lt.host.template',return_value='image')
    def test_native_mask(self, _):
        ids = torch.tensor([[4]+[151655]*256+[7]+[151655]*256+[8]])
        grid = torch.tensor([[1,32,32]]*2)
        raw = torch.arange(ids.numel()).reshape(1,1,-1).expand(3,1,-1)
        batch = SimpleNamespace(input_ids=ids,image_grid_thw=grid,attention_mask=torch.ones_like(ids))
        host = SimpleNamespace(side=448,proc=lambda **kw:batch,
                               model=SimpleNamespace(get_rope_index=lambda *args,**kw:(raw,None)))
        layout = [dict(idx=[0,2]),dict(idx=[255])]
        pos = raw[:,0,[0,1,3,257,513,514]]
        check_positions(host,dict(prompt='q'),layout,pos)
        with self.assertRaises(ValueError):
            check_positions(host,dict(prompt='q'),layout,pos+1)

    @patch('lt.request_fixed.check_positions')
    @patch('lt.request_fixed.EOS',(2,3))
    def test_drift_after_eos(self, _):
        ids = [1,2,4,5,6,7,1,0]
        # Physical prefill length and the last M-RoPE coordinate intentionally differ.
        x = torch.zeros(4,8)
        pos = torch.tensor([[0,2,3,11]]*3)
        def cache(n):
            block = torch.zeros(1,4,n,128)
            return SimpleNamespace(key_cache=[block]*28,value_cache=[block]*28)
        def logits(i):
            return torch.nn.functional.one_hot(torch.tensor(ids[i]),8).float()
        def lm(position_ids,cache_position,past_key_values,**kw):
            i = int(cache_position[-1])-3
            if not i:
                self.assertIsNone(past_key_values)
                self.assertTrue(torch.equal(position_ids[:,0],pos))
                self.assertTrue(torch.equal(cache_position,torch.arange(4)))
            else:
                self.assertEqual(past_key_values.key_cache[0].shape[2],3+i)
                self.assertEqual(kw['input_ids'].item(),ids[i-1])
                self.assertEqual(position_ids[:,0,0].tolist(),[11+i]*3)
            return SimpleNamespace(past_key_values=cache(4+i),last_hidden_state=logits(i)[None,None,:])
        def dense(batch):
            z,coords,_,_ = batch[0]
            i = len(z)-4
            self.assertEqual(coords[0,-1],11+i)
            self.assertEqual(z[4:,0].tolist(),ids[:i])
            y = logits(i)
            if i==where:
                y[0] = 1.25
            return y[None]
        model = SimpleNamespace(lm_head=lambda y:y,
                                get_input_embeddings=lambda:lambda z:z[:,None].expand(-1,8).float())
        host = SimpleNamespace(lm=lm,model=model,logits=dense)
        generation = (logits(0),ids,None,None,None,None,cache(11))
        args = host,(x,pos,[],[]),generation,{},[]
        where = 6
        record = dict(stop='fixed',input_length=4,ids=ids,pilot_delta=0.,decode_audit=verify(*args))
        self.assertEqual(audit(record),(2,1))
        for key,value in (('cache_length',9),('max_absolute',.1)):
            broken = copy.deepcopy(record)
            broken['decode_audit']['steps'][6][key]=value
            with self.assertRaises(ValueError):
                audit(broken)
        for where in (0,1):
            with self.assertRaises(ValueError):
                verify(*args)
        where = 6
        generation[-1].value_cache[3][0,0,-1,0]=1
        with self.assertRaises(ValueError):
            verify(*args)


if __name__=='__main__':
    unittest.main()
