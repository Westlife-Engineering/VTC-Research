def test_no_leak():
    from trayread.prefix import attention
    import torch
    for p,q in [(3,4),(11,8)]:
        m=attention(p,q,True,'cpu')
        assert torch.equal(attention(p,q,False,'cpu'),torch.ones_like(m).tril())
        assert torch.all(m.diagonal()) and not torch.any(m.triu(1))
        for i in range(15):
            row=p+(i+1)*q-1
            keys=torch.where(m[row])[0].tolist()
            assert keys==list(range(p))+list(range(p+i*q,p+i*q+q))

def test_prefix_shape():
    from trayread.prefix import build
    from engine import IMAGE_TOKEN
    import torch
    p=6
    t=dict(pre=p,emb=torch.zeros(27,1),pos=torch.arange(27).repeat(3,1),ids=torch.zeros(1,27,dtype=torch.long))
    t['ids'][0,p+1:p+17]=IMAGE_TOKEN
    v=torch.arange(240.).view(15,16,1)
    for size in [60,240]:
        a,idx,c=build(t,v,'separate',size)
        b,j,d=build(t,v,'shared',size)
        r,k,f=build(t,v,'shared_reverse',size)
        assert d==f and c['prefill']-d['prefill']==14*p
        assert c['allowed']-d['allowed']==14*p*(p+1)//2
        assert j.tolist()==k.tolist() and idx.item()==j[0]
        assert d['unit']==size//15+5
        m=b['attention_mask'][0,0]
        for i in range(15):
            keys=m[j[i]]==0
            assert torch.equal(a['inputs_embeds'][i],b['inputs_embeds'][0,keys])
            assert torch.equal(a['position_ids'][:,i],b['position_ids'][:,0,keys])
            assert torch.equal(a['inputs_embeds'][14-i],r['inputs_embeds'][0,keys])
