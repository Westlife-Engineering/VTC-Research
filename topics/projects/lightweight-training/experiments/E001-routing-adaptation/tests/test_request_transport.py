"""CPU checks for extra timing boundaries and independent transfer clocks."""
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import torch

from lt.request_paths import select_slots
from lt.request_protocol import CATALOG, EXP, describe, read
from lt.request_transport import inspect_query, read_query, verify_query, windows


class Transfer(unittest.TestCase):
    def test_overlap_is_a_span(self):
        base = dict(start=0,vision=7,block_start=10,block_done=17,ready=20,joined=22)
        for h0,h1,a,b,c in ((2,5,3,0,0),(5,15,5,5,0),(9,19,1,7,2),(11,13,0,2,0),(18,21,0,0,3)):
            events = dict(base,copy_start=h0,copy_done=h1)
            host = dict(base,copy_start=.1,copy_done=.2)
            row = windows(events,host,False)
            self.assertEqual((row['before_blocks'],row['in_blocks'],row['after_blocks']),(a,b,c))
            self.assertEqual(row['wait_tail'],2)
            self.assertEqual(row['copy_span'],a+b+c)
            with self.assertRaises(ValueError):
                windows(events,host,True)
        host = dict(base,copy_start=11,copy_done=12)
        windows(host,host,True)
        with self.assertRaises(ValueError):
            windows(dict(host,joined=9),host,True)

    def test_first_block_hook_scope(self):
        class Vision(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList([torch.nn.Identity(),torch.nn.Identity()])
            def forward(self,x):
                events.append('vision')
                return self.blocks[-1](self.blocks[0](x))
        vi = Vision()
        h = SimpleNamespace(vi=vi)
        stream = Mock()
        for late,tr in ((True,Mock()),(False,Mock()),(True,None)):
            events = []
            def submit(*args):
                events.append('send')
                return 'new',dict(z=Mock())
            with patch('lt.request_legacy.prefetch',side_effect=submit), patch('torch.cuda.current_stream') as main:
                q,lib,payload = inspect_query(lambda item,x:item.vi(x),h,1,
                    dict(route='R69-MAD',tower=late),'old','part',stream,tr)
                self.assertEqual((q,lib),(1,'new'))
                self.assertEqual(events,['vision','send'] if late else ['send','vision'])
                payload['z'].record_stream.assert_called_once_with(main())
                main().wait_stream.assert_called_once_with(stream)
            self.assertFalse(vi._forward_pre_hooks)
            self.assertFalse(vi.blocks[-1]._forward_hooks)
            self.assertFalse(vi.blocks[0]._forward_pre_hooks)
        with patch('lt.request_legacy.prefetch',side_effect=ValueError):
            with self.assertRaises(ValueError):
                inspect_query(lambda item,x:item.vi(x),h,1,dict(route='R69-MAD',tower=True),
                              'lib','part',stream,None)
        self.assertFalse(vi.blocks[0]._forward_pre_hooks)

    def test_file(self):
        buf = BytesIO()
        Image.new('RGB',(1024,1024),'black').save(buf,format='JPEG')
        row = dict(image='fake',rgb_sha256=sha256(b'1024x1024\n'+bytes(3*1024**2)).hexdigest())
        with patch('lt.request_transport.read_member',return_value=buf.getvalue()) as loader:
            (im,ref),diag = read_query(row)
            loader.assert_called_once_with('fake')
            self.assertEqual(diag['source_bytes'],len(buf.getvalue()))
            self.assertIsNone(ref)
            verify_query(im,row)
            with self.assertRaises(ValueError):
                verify_query(im,dict(row,rgb_sha256='wrong'))

    def test_current_product_matches_original_router(self):
        from dataclasses import dataclass
        from lt.request_legacy import current_product
        from lt.timing_bank import TimingBank
        @dataclass
        class Storage:
            raw: dict
        raw = {key: torch.ones(i+1) for i,key in enumerate(('merger','layer8','layer16','layer24','window3'))}
        short = {k:v.clone() for k,v in raw.items() if k!='window3'}
        short['merger'] = raw['merger']
        size = sum(v.nbytes for v in (*raw.values(),*short.values()))-raw['merger'].nbytes
        router = SimpleNamespace(bank=Storage(raw))
        bank = TimingBank(torch.device('cpu'),{'c':(router,short,1.)},dict(products={'c':dict(unique_tensor_bytes=size)}))
        # Substitute CPU storage for the upload. The read-side helper still calls the real router.
        with patch.object(torch.Tensor,'is_pinned',return_value=True), patch('torch.cuda.synchronize'), \
             patch('torch.cuda.memory_allocated',side_effect=[0,size]):
            ready, log = current_product(bank,'c')
            self.assertEqual(log['transfer_bytes'],size)
            p61,r69,_ = ready.products['c']
            self.assertIsNot(p61,router)
            self.assertIs(p61.bank.raw['merger'],r69['merger'])
            self.assertEqual(ready.resident_category,'c')
            self.assertEqual(set(p61.bank.raw)-set(r69),{'window3'})
            short['merger'] = raw['merger'].clone()
            with self.assertRaisesRegex(ValueError,'unshared'):
                current_product(bank,'c')

    def test_product_receipts_and_bytes(self):
        from lt.request_audit import check_payload, check_product_loads
        cat = read(EXP/'configs'/CATALOG)
        for invalid in ('none.P61-160510.72.hot','d5m.R69-MAD.192.hot','none.wide.192.hot'):
            with self.assertRaises(ValueError):
                describe(invalid,cat,672)
        for route,branch,need in [('P61-160510','L',666<<20),('P61-160510','B',(666<<20)+4608),
                                  ('R69-MAD','H',261<<20)]:
            meta = dict(bank_bytes=need,branch=branch,bank_references=32)
            entry = dict(branch=branch,layout=[dict(meta=meta)])
            for mode in ('hot','ahead','solo'):
                arm = describe('none.'+route+'.192.'+mode,cat,672)
                self.assertEqual((arm['mode'],arm['kr']),('solo',0))
                check_payload(dict(entry,transfer_bytes=0 if mode=='hot' else need),arm)
                with self.assertRaisesRegex(ValueError,'reference transfer'):
                    check_payload(dict(entry,transfer_bytes=need if mode=='hot' else 0),arm)
        records = [dict(category='part',repeat=r,index=0,elapsed_ns=1000,transfer_bytes=(801<<20)+4608,
                        allocated_bytes=(802<<20)) for r in range(-1,3)]
        rows = [dict(category='part')]
        output = {}
        check_product_loads(records,rows,rows,3,output)
        self.assertEqual(output['product_loads'],3)
        self.assertEqual(output['product_p50_ms'],.001)
        for invalid in (records[:-1],records[::-1],[dict(r,allocated_bytes=0) for r in records]):
            with self.assertRaisesRegex(ValueError,'product loads'):
                check_product_loads(invalid,rows,rows,3,{})

    def test_all_or_no_visual_reference(self):
        catalog = read(EXP/'configs'/CATALOG)
        query,ref = [dict(hw=(16,16),z=torch.randn(256,4)) for _ in range(2)]
        held = describe('none.full.256.held',catalog,448)
        native = describe('none.full.256.both',catalog,448)
        single = describe('none.full.256.solo',catalog,448)
        for a in (held,native):
            r,q = select_slots(None,a,query,ref,{},'part')
            self.assertTrue(torch.equal(r['z'],ref['z']) and torch.equal(q['z'],query['z']))
            self.assertEqual(r['meta']['name'],'full')
        q, = select_slots(None,single,query,None,{},'part')
        self.assertTrue(torch.equal(q['z'],query['z']))
        for invalid in ('none.wide.16.held','none.wide.16.solo','none.wide.16.tower','a7m.full.256.held'):
            with self.assertRaises(ValueError):
                describe(invalid,catalog,448)


if __name__=='__main__':
    unittest.main()
