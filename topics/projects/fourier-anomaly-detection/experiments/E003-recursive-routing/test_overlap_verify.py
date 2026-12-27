"""R94 synthetic evidence. No access to products, devices or registered experiments."""
from copy import deepcopy
import hashlib
import json
import math
import unittest

import overlap_verify as ov


TIMELINES = {
    "r94_00": """prepare prepared send_merger take_merger merger
        send_layer8 take_layer8 search_8 send_layer16 take_layer16 search_16
        send_layer24 take_layer24 search_24 maps_host selected""",
    "r94_10": """send_layer8 send_layer16 send_layer24 send_merger prepare prepared
        take_merger merger take_layer8 search_8 take_layer16 search_16 take_layer24 search_24
        maps_host selected""",
    "r94_01": """prepare hook_8 send_layer8 take_layer8 search_8
        hook_16 send_layer16 take_layer16 search_16 hook_24 send_layer24 take_layer24 search_24
        prepared send_merger take_merger merger join maps_host selected""",
    "r94_11": """send_layer8 send_layer16 send_layer24 send_merger prepare
        hook_8 take_layer8 search_8 hook_16 take_layer16 search_16 hook_24 take_layer24 search_24
        prepared take_merger merger join maps_host selected""",
}


def fixture(n=12,low=True):
    product = "MVTec/toothbrush" if n==12 else "VisA/pcb1"
    normal,source,gate = "a"*64,"b"*64,"r66_typical_uen_mad"
    fitted = dict(file="c"*64,gate=gate,normal=normal,product=product,threshold=4.)
    fit = hashlib.sha256(json.dumps(fitted,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    merger,layer = n*576*3584*2,n*576*1280*2
    size = merger+3*layer
    cold = dict(normal=n*9216,dist=n*4,merger=merger,mapped_middle=12*layer,gathered_middle=3*layer,
                legacy_stats=144,fits_json=12345,local_indices=n*5184)
    trace = dict(bank_signature="d"*64,gate_arm=gate,fit_sha=fit,fits_sha="c"*64,references=n,
                 merger_bytes=merger,middle_bytes=3*layer,statistic_bytes=8,resident_bytes=size+8,
                 middle_rows=n*576,pair_count=3*2304*576*n)
    library = dict(trace,source=source,normal=normal,cold=cold,pinned=True,high_action="X_OO_8_FO",
                   tensor_bytes=size,tensors=dict(merger=merger,layer8=layer,layer16=layer,layer24=layer))
    action = "X_RO_2_FO" if low else "X_OO_8_FO"
    common = dict(trace,role="A",id="one",sha256="e"*64,grid=[24,24],n=576,text_rows=37,
                  ids_hash="1"*64,visual_hash="2"*64,mask_hash="3"*64,position_hash_full="4"*64,
                  position_hash="5"*64,score=1.,yes=-1.,no=-2.,k=192,selected=list(range(192)),
                  action=action,steps=192,tracks={action:192},branch="L" if low else "H",
                  signals=dict(pool=math.nextafter(32.,0.) if low else 32.,cut=32.),x=None,
                  dual=False,residual_used=low,local_used=False,bank_bytes=size)
    proof = dict(order=list(range(191,-1,-1)),maps_sha="6"*64,merger_sha="7"*64,gram_sha="8"*64,
                 hit=1,defect=2,coverage=.25)
    parent = dict(common,**proof,arm="r69_mad",readout_arm="r69_mad",cold=cold)
    residual = dict(nn_sha="9"*64,direction_sha="a"*64,residual_sha="f"*64,fallback=0)
    if not low:
        residual = dict.fromkeys(residual,None)
    meta,quality,timed = {},{},{}
    for a,timeline in TIMELINES.items():
        early,search = (c=="1" for c in a[-2:])
        controls = dict(parent="r69_mad",early_upload=early,early_search=search)
        meta[a] = deepcopy(dict(library,**controls))
        events = timeline.split()
        sends = [k[5:] for k in events if k.startswith("send_")]
        needs = [k[5:] for k in events if k.startswith("take_")]
        row = dict(common,**controls,arm=a,upload_order=sends,consume_order=needs,
                   search_order=[8,16,24],hook_layers=[8,16,24] if search else [],
                   upload_count=4,copy_waits=4*int(early),search_joined=search,merger_queries=1)
        audit = dict(timeline=events,remaining_maps=0,remaining_uploads=0,remaining_blocks=0,
                     remaining_hooks=0,remaining_similarity=False)
        quality[a] = deepcopy(dict(row,**proof,**residual,readout_arm=a,overlap_audit=audit))
        timed[a] = deepcopy(dict(row,pass_id=0,request=1,ms=1.5))
    return product,meta,quality,timed,parent


class Checks(unittest.TestCase):
    def test_boundary_and_schedules(self):
        self.assertEqual(list(TIMELINES),ov.ARMS)
        for n in (12,32):
            for low in (False,True):
                key,meta,q,t,p = fixture(n,low)
                ov.check_group(q,p,meta,audit=True)
                ov.check_group(list(reversed(list(q.values()))),p,meta,audit=False)
                for a,r in t.items():
                    ov.check_library(a,key,meta[a])
                    ov.check_fit(key,r,meta[a])
                    ov.check_request(r,meta[a])
                    ov.check_request(q[a],meta[a],audit=True)
                    ov.match_path(r,q[a])
                    ov.match_path(dict(r,pass_id=1,ms=2.5,request=77),r,repeat=True)
                    ov.check_request(dict(r,role="latency_warm",pass_id=-1),meta[a])
                    replay = {k:v for k,v in q[a].items() if k not in ov.QUALITY_ONLY}
                    ov.match_path(replay,q[a])
                    ov.match_path(replay,replay,repeat=True)

    def test_library_and_fit(self):
        key,meta,q,t,p = fixture(32)
        a = ov.ARMS[0]
        m = meta[a]
        for bad in (dict(pinned=1),dict(statistic_bytes=80),dict(resident_bytes=m["tensor_bytes"]),
                    dict(high_action="j12_joint"),dict(pair_count=3*2304**2*32),
                    dict(cold=dict(m["cold"],legacy_stats=8)),dict(normal="?"*64),
                    dict(tensors=dict(m["tensors"],layer16=m["tensors"]["layer16"]*4)),
                    dict(cold=dict(m["cold"],local_indices=0)),dict(early_upload=True)):
            with self.subTest(bad=bad),self.assertRaises(AssertionError):
                ov.check_library(a,key,dict(m,**bad))
        with self.assertRaises(AssertionError):
            ov.check_library(a,"MVTec/toothbrush",m)
        with self.assertRaises(AssertionError):
            ov.check_fit("VisA/pcb2",q[a],m)
        with self.assertRaises(AssertionError):
            ov.check_fit(key,dict(t[a],signals=dict(pool=31.,cut=33.)),m)
        with self.assertRaises(AssertionError):
            ov.check_request(dict(t[a],fit_sha="1"*64),m)

    def test_order_and_cleanup(self):
        _,meta,q,t,_ = fixture()
        for a in ov.ARMS:
            row,lib = q[a],meta[a]
            with self.assertRaises(AssertionError):
                ov.check_request(dict(row,fallback=576),lib,audit=True)
            ov.check_request(dict(row,fallback=576,residual_sha=row["gram_sha"]),lib,audit=True)
            witness = row["overlap_audit"]
            events = witness["timeline"]
            for i in range(len(events)-1):
                swap = events.copy()
                swap[i:i+2] = reversed(swap[i:i+2])
                err = dict(row,overlap_audit=dict(witness,timeline=swap))
                with self.subTest(arm=a,step=i),self.assertRaises(AssertionError):
                    ov.check_request(err,lib,audit=True)
            for k in witness.keys()-{"timeline"}:
                err = dict(row,overlap_audit=dict(witness,**{k:True if k=="remaining_similarity" else 1}))
                with self.assertRaises(AssertionError):
                    ov.check_request(err,lib,audit=True)
            for k in ("upload_order","consume_order","hook_layers","search_order"):
                with self.assertRaises(AssertionError):
                    ov.check_request(dict(t[a],**{k:t[a][k]+["extra"]}),lib)
            for k in ("early_upload","early_search","search_joined"):
                with self.assertRaises(AssertionError):
                    ov.check_request(dict(t[a],**{k:not t[a][k]}),lib)
            for k in ("upload_count","merger_queries","bank_bytes","copy_waits"):
                with self.assertRaises(AssertionError):
                    ov.check_request(dict(t[a],**{k:t[a][k]+1}),lib)

    def test_quality_and_parent(self):
        _,m,q,_,p = fixture()
        a = ov.ARMS[-1]
        for diff in (dict(readout_arm=ov.ARMS[0]),dict(nn_sha="a"*64),dict(direction_sha="1"*64),
                     dict(residual_sha="7"*64),dict(fallback=1),dict(maps_sha="3"*64),
                     dict(order=q[a]["selected"]),dict(id="other"),dict(coverage=.5),
                     dict(visual_hash="5"*64),dict(gram_sha="6"*64),dict(no=-3.,score=2.)):
            with self.subTest(diff=diff),self.assertRaises(AssertionError):
                ov.check_group(dict(q,**{a:dict(q[a],**diff)}),p,m,audit=False)
        for diff in (dict(arm="r69_pair"),dict(readout_arm="r69_pair"),dict(role="calibration"),
                     dict(signals=dict(pool=1.,cut=32.)),dict(position_hash="7"*64),
                     dict(cold=dict(p["cold"],fits_json=58)),dict(merger_sha="6"*64),
                     dict(order=p["selected"]),dict(yes=-.5,score=1.5)):
            with self.assertRaises(AssertionError):
                ov.check_group(q,dict(p,**diff),m,audit=True)
        with self.assertRaises(AssertionError):
            ov.check_group([q[a]]*4,p,m,audit=False)
        _,m,q,_,p = fixture(low=False)
        q[a]["nn_sha"] = "6"*64
        with self.assertRaises(AssertionError):
            ov.check_group(q,p,m,audit=True)

    def test_timing_is_not_a_replay(self):
        _,m,q,t,p = fixture()
        a = ov.ARMS[2]
        row = t[a]
        for k in ov.QUALITY_ONLY:
            with self.subTest(k=k),self.assertRaises(AssertionError):
                ov.match_path(dict(row,**{k:q[a][k]}),q[a])
        for diff in (dict(search_reused=True),dict(route_reused=True),dict(cache_run="R01"),
                     dict(signals=dict(pool=32.,cut=32.)),dict(dual=0),dict(residual_used=False),
                     dict(steps=191),dict(selected=[False,*range(1,192)]),dict(branch="H"),
                     dict(signals=dict(pool=float("nan"),cut=32.)),dict(score=1.0001)):
            with self.assertRaises(AssertionError):
                ov.check_request(dict(row,**diff),m[a])
        with self.assertRaises(AssertionError):
            ov.match_path(row,p)
        with self.assertRaises(AssertionError):
            ov.match_path(row,q[ov.ARMS[0]])
        with self.assertRaises(AssertionError):
            ov.match_path(dict(row,pass_id=1,visual_hash="0"*64),row,repeat=True)
        with self.assertRaises(AssertionError):
            ov.match_path(row,row,repeat=True)


if __name__=="__main__":
    unittest.main()
