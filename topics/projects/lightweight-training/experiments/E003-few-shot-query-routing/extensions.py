"""Independent numerical replay and routing diagnostics. No development masks are used here."""
from collections import Counter
import gzip
import json

import torch
import engine as e
from engine import check, event, sync, tensor_hash, log, write, SINGLES
from lt.host import make_slots
from lt.learn import model_hash
import routing
import routing_extra as rx
from study import build_arms

OLD_HASH='86321daa2459cf8aea2898c497467295c03a121253f0210c59c98721f243fa6e'


def margin(values):
    first,second=sorted(values,reverse=True)[:2]
    return first-second


def diagnostics(r, q, refs, head):
    wide=routing.diagnose(q,refs,'wide')
    rel=routing.diagnose(q,refs,'r2')
    equiv=routing.score(q,refs,'r2',weight=0)
    inputs=rx.r3_inputs(q,refs)
    score,weights=head(inputs,return_weights=True)
    uniform=rx.R3Head().to(q.blocks.device).eval()(inputs)
    check(torch.equal(wide.scores,equiv) and torch.equal(rel.scores,inputs.distances.amin(0)) and
          torch.equal(uniform,rel.patch_cost.amax(-1).mean(0)),'route controls')
    per=rel.patch_cost.amax(-1)
    out=dict(group_id=r['group_id'],view_id=r['view_id'],router_support_ids=[v for _,v,_ in r['refs']],
             wide=tensor_hash(wide.scores),r2=tensor_hash(rel.scores),r3=tensor_hash(score),
             nearest_changes=int((wide.nearest!=rel.nearest).sum()),opportunities=wide.nearest.numel(),
             empty_pairs=rel.empty_pairs.tolist(),center_wide=float(wide.center.mean()),
             center_rel=float(rel.center.mean()),relation=float(rel.relation.mean()),
             r3_mean_abs_weight_change=float((weights-.5).abs().mean()),
             r3_max_abs_weight_change=float((weights-.5).abs().max()),
             r3_mean_score_change=float((score-uniform).abs().mean()),
             r2_best_ref_switch=int((wide.patch_cost.amax(-1).argmin(0)!=per.argmin(0)).sum()),
             budgets={})
    for k in (16,64):
        top={name:routing.select(v,k) for name,v in (('wide',wide.scores),('r2',rel.scores),
               ('r3',score),('equal',uniform))}
        w,t=top['wide'],top['r2']
        border=~q.mask.all(-1)
        inter=len(set(w.tolist())&set(t.tolist()))
        out['budgets'][str(k)]=dict(intersection=inter,jaccard=inter/(2*k-inter),
             wide_boundary=int(border[w].sum()),r2_boundary=int(border[t].sum()),
             first_nearest_change=float((wide.nearest[:,t]!=rel.nearest[:,t]).float().mean()),
             r3_vs_equal_exchanged=len(set(top['r3'].tolist())-set(top['equal'].tolist())),
             r2_larger_center=float((rel.center[:,t]-wide.center[:,t]).mean()),
             r2_relation=float(rel.relation[:,t].mean()),idx={m:s.tolist() for m,s in top.items()})
    return out


@torch.no_grad()
def replay(host,job,out):
    """Compare E001 make_slots + inline Adapter B4 to E003 pre-adapted B3 and B1."""
    check(job['split']=='dev1' and job['support_seed']==42, 'dev1 bridge only')
    import r3_train
    rows=e.panel('dev1')
    bank=e.Bank(host,rows,2,audit=True)
    arms=build_arms(job['arms'],host.device)
    check([a.k for a in arms]==[16,64] and
          all(a.which=='A' and a.mode=='wide' and a.net.kind is None and a.position=='p0' for a in arms)
          and arms[0].net is arms[1].net,'bridge arms')
    adapter=arms[0].net.adapter
    checkpoint=model_hash(adapter)
    check(checkpoint==e.weights(adapter),'model digest convention')
    head=r3_train.load_head(job['r3'],host.device)
    t=sync()
    torch.cuda.reset_peak_memory_stats()
    fields=(*SINGLES,'binding')
    counts=Counter()
    with gzip.open(out/'bridge.jsonl.gz','xt') as f, gzip.open(out/'neighbors.jsonl.gz','xt') as nf:
        for i,r in enumerate(rows):
            feat=e.query(host,r,True)
            original=[{key:(v.to(host.device) if torch.is_tensor(v) else v)
                       for key,v in bank.orig[vid].items()} for _,vid,_ in r['refs']]
            a,refs,ids=bank.get(r,'AB')
            pre=routing.prepare(feat['h16'])
            log(nf,**diagnostics(r,pre,refs,head))
            for n in (1,2):
                parent=e.Routes(feat,original[:n])
                for mode,expected in (('wide',parent.wide),('global',parent.deviation)):
                    _,scores=e.routed(feat,refs[:n],ids[:n],mode,16)
                    check(scores.tolist()==expected, 'E001 route differs')
                    counts['maps']+=1
            old=e.Routes(feat,original[:1])
            for arm in arms:
                slots=make_slots(old,'wide',arm.k,[16])
                raw,_=e.routed(feat,refs[:1],ids[:1],'wide',arm.k)
                for source,actual in zip(slots,(a,raw),strict=True):
                    check(all(torch.equal(source[key],actual[key]) for key in ('idx','z')),'slot mismatch')
                new=arm.net.apply_slot(raw,e.seed_for(r))[0]
                legacy=[host.pack(slots,r['questions'][name],adapter) for name in fields]
                current=[arm.net.pack(host,a,new,r['questions'][name],'p0',e.seed_for(r)) for name in SINGLES]
                check(all(torch.equal(x[0],y[0]) and torch.equal(x[1],y[1]) and x[2:]==y[2:]
                      for x,y in zip(legacy[:3],current,strict=True)), 'E001 packed input')
                logits4=host.logits(legacy)
                logits3=host.logits(current)
                for j,name in enumerate(fields):
                    packed=legacy[j]
                    q=r['questions'][name]
                    record=dict(group_id=r['group_id'],arm=arm.name,field=name,qid=q['question_id'],
                                input_sha=tensor_hash(packed[0]),pos_sha=tensor_hash(packed[1]),
                                idx=raw['idx'].tolist(),raw=tensor_hash(raw['z']),length=len(packed[0]))
                    values={'b4':logits4[j]}
                    if name in SINGLES:
                        values.update(b3=logits3[j],b1=host.logits([current[j]])[0])
                    for key,vector in values.items():
                        check(torch.isfinite(vector).all().item(),'nonfinite replay logits')
                        token=int(vector.argmax())
                        logits=vector[packed[2]].tolist()
                        record[key]=dict(first=token,logits=logits,margin=margin(logits),
                                         target_margin=logits[q['target']]-max(x for z,x in enumerate(logits)
                                                                             if z!=q['target']))
                        counts[key]+=1
                        if key!='b4':
                            record[key]['max_vocab_delta']=float((logits4[j]-vector).abs().max())
                            counts[key+'_flips']+=int(token!=record['b4']['first'])
                    log(f,**record)
            if (i+1)%32==0:
                event('replay',n=i+1,seconds=sync()-t)
    check(counts['b1']==counts['b3']==1152 and counts['b4']==1536 and counts['maps']==768,'replay sizes')
    return dict(counts=dict(counts),elapsed=sync()-t,mem=e.memory(),weights=checkpoint,
                historical_hash=OLD_HASH,historical_match=checkpoint==OLD_HASH,
                note='New training. Legacy evaluator and numerical bridge on identical dev1 prompts.')


def main(host,job,out):
    if job['action']=='replay':
        return replay(host,job,out)
    raise ValueError(job['action'])


if __name__=='__main__':
    e.run(main)
