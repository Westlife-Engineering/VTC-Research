"""D65a. Pure in-memory faults only. The registered check exercises all 829 actual tickets."""
from copy import deepcopy
from hashlib import sha256
from blind.guard import require
from sealproof.custody import SLOTS,verify_panel,verify_stream,validate_rgb


def exercise(actual,expected,compare):
    panel,rgb=actual["panel"],actual["rgb"]
    validate_rgb(panel,rgb)
    compare(expected,actual)
    rejected=[]
    def deny(tag,fn):
        try:
            fn()
        except ValueError:
            rejected.append(tag)
            return
        raise AssertionError("unexpected pass: "+tag)

    def panels(tag,alter,structural=False):
        b=deepcopy(panel)
        alter(b)
        if structural:
            deny(tag,lambda:verify_panel(b))
        else:
            verify_panel(b)
            deny(tag,lambda:compare(expected,{**actual,"panel":b}))

    def swap(a,b,i=0,j=0):
        a[i],b[j]=b[j],a[i]

    def equal(b,slot,n):
        a,c=[z for z in b if len(z[slot])==n]
        a[slot],c[slot]=c[slot],a[slot]

    panels("same_n_donors",lambda b:equal(b,"donors",30))
    panels("same_n_query",lambda b:equal(b,"dev",43))
    panels("swap_batch_codes",lambda b:swap(b[0],b[1],"batch","batch"))
    panels("batch_order",lambda b:b.reverse())
    panels("role_exchange",lambda b:swap(b[0]["train"],b[0]["donors"]))
    panels("support_order",lambda b:b[0]["ref"].reverse())
    panels("query_order",lambda b:b[0]["dev"].reverse())
    panels("missing",lambda b:b[0]["train"].pop(),True)
    panels("duplicate",lambda b:b[0]["ref"].__setitem__(1,b[0]["ref"][0]),True)
    q,u=panel[0]["dev"][:2]
    fake=deepcopy(actual)
    swap(fake["routes"],fake["routes"],q,u)
    for j in (q,u):
        fake["routes"][j]["id"]=j
    swap(fake["rgb"],fake["rgb"],q,u)
    validate_rgb(panel,fake["rgb"])
    deny("routes_and_rgb_together",lambda:compare(expected,fake))
    deny("routes_only",lambda:compare(expected,{**actual,"routes":fake["routes"]}))
    deny("rgb_only",lambda:compare(expected,{**actual,"rgb":fake["rgb"]}))
    fake=deepcopy(actual)
    swap(fake["labels"],fake["labels"],q,u)
    deny("same_role_labels",lambda:compare(expected,fake))
    deny("rgb_missing",lambda:validate_rgb(panel,{k:v for k,v in rgb.items() if k!=q}))

    # One synthetic execution per ticket. The real caller owns its complete expected arm schedule.
    schedule=[(b["batch"],slot,"audit",t) for b in panel for slot in SLOTS for t in b[slot]]
    stream=[dict(batch=b,phase=s,arm=a,ticket=t,ordinal=i,sent=rgb[t],received=rgb[t])
            for i,(b,s,a,t) in enumerate(schedule)]
    require(verify_stream(panel,rgb,schedule,stream),"valid stream")
    def corrupt(tag,alter):
        fake=deepcopy(stream)
        alter(fake)
        deny(tag,lambda:verify_stream(panel,rgb,schedule,fake))

    corrupt("both_endpoints_same_wrong_image",lambda f:f[0].update(sent=f[1]["sent"],received=f[1]["sent"]))
    corrupt("receiver_only",lambda f:f[0].update(received=f[1]["sent"]))
    corrupt("stream_removed",lambda f:f.pop())
    corrupt("stream_extra",lambda f:f.append(f[-1]))
    corrupt("stream_swapped",lambda f:swap(f,f,0,1))
    corrupt("stream_arm",lambda f:f[0].update(arm="unplanned"))
    corrupt("stream_phase",lambda f:f[0].update(phase="train"))
    corrupt("stream_ordinal_bool",lambda f:f[0].update(ordinal=False))
    return rejected


def test_synthetic_schedule():
    h=lambda x:sha256(str(x).encode()).hexdigest()
    it=iter(range(835))
    panel=[]
    for n,m in ((31,43),(27,43),(32,106),(29,102),(30,107),(30,105)):
        b={"batch":h(next(it))[:32]}
        for slot,count in zip(SLOTS,(8,16,n,m),strict=True):
            b[slot]=[h(next(it))[:32] for _ in range(count)]
        panel.append(b)
    rgb={q:h(q) for b in panel for s in SLOTS for q in b[s]}
    validate_rgb(panel,rgb)
    b=panel[0]
    q,u=b["ref"][:2]
    planned=[(b["batch"],"ref","audit",q)]
    row=dict(batch=b["batch"],phase="ref",arm="audit",ticket=q,ordinal=0,sent=rgb[q],received=rgb[q])
    require(verify_stream(panel,rgb,planned,[row]),"positive control")
    try:
        verify_stream(panel,rgb,planned,[dict(row,sent=rgb[u],received=rgb[u])])
    except ValueError:
        return
    raise AssertionError("two-ended mismatch")
