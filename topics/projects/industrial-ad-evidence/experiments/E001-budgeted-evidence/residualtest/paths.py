"""Exact spatial transport and telescoping of the coverage changes for frozen reports."""
import numpy as np
import pandas as pd
from common import OUT, expired, parent_file, save
from scorecard import parents, read
from contrast.score import P
from peakspace.peaks import select
from reexpand.dense import head,centers
from residualtest.measure import arm_id, annotation, support, quality, TAB
from reviewpath.cpu import Review


def transported(f,pre,key,scope):
    old = f[pre+"OO.field"]
    raw = f[pre+"RO.field"]
    to = f["undo"].astype(int)
    j = np.arange(len(to))
    ideal = np.empty_like(raw)
    ideal[j[:,None],to] = old
    expected = select(ideal,56,"far32")
    actual = select(raw,56,"far32")
    origin = select(old,56,"far32")
    target = to[j[:,None],origin.positions]
    changed = expected.positions!=target
    before = origin.score
    ideal_score = expected.score
    allowed = ((target[:,0]//56-target[:,1]//56)**2+(target[:,0]%56-target[:,1]%56)**2)*1024**2 > (32*56)**2
    assert not np.any((ideal_score<before)&allowed)
    out = []
    for label,s in scope.items():
        diff = actual.score - ideal_score
        d = raw[s]-ideal[s]
        out.append(dict(**key,group=label,n=len(s),peak_moved=(actual.positions[s]!=origin.positions[s]).any(1).sum(),
            permuted_rows=(target[s]!=origin.positions[s]).any(1).sum(),first_swap=changed[s,0].sum(),
            runner_swap=changed[s,1].sum(),blocked=(~allowed[s]).sum(),far_gain=(ideal_score[s]>before[s]).sum(),
            far_loss=(ideal_score[s]<before[s]).sum(),round_peaks=(actual.positions[s]!=expected.positions[s]).any(1).sum(),
            raw_score_max=abs(actual.score[s]-before[s]).max(),round_score_max=abs(diff[s]).max(),
            round_heat_max=abs(d).max(),mean_heat=abs(d).mean(),restore_max=abs(f[pre+"uO.field"][s]-old[s]).max(),
            bank_max=abs(f[pre+"OR.field"][s]-old[s]).max(),both_max=abs(f[pre+"RR.field"][s]-raw[s]).max()))
        if pre=="11":
            assert not d.any() and not any(out[-1][k] for k in ("round_score_max","bank_max","both_max","restore_max"))
    return out


def inspect(job,summary,p,engine):
    cfg = read(job)
    k = cfg["k"]
    rows,g,mask = annotation(p,read(job,p+".json"))
    n = len(rows)
    t = g["pos"][g["tiny"][g["pos"]]]
    model = head(cfg["fit"],p)
    changes,counts,perm = [],[],[]
    cache = {}
    with np.load(parent_file(job,p+".npz")) as f, np.load(parent_file(summary,arm_id(p,cfg))) as m:
        j = np.arange(len(f["fine"]))
        kept = np.zeros((len(j),3136),bool)
        kept[j[:,None],f["fine"]] = True
        prop,_,parts = support(kept,mask)
        np.testing.assert_array_equal(m["prop"],prop)
        for pre in ("11","12"):
            meta = dict(k=k,stop=int(pre),product=p)
            if "R" in cfg["types"]:
                perm += transported(f,pre,meta,dict(all=j,dev=np.arange(16,n),tiny=t))
            orig = pre+"OO.new."
            s0 = m[orig+"s"]
            a0 = m[orig+"alarm"]
            v0 = m[orig+"area"]
            pt0 = m[orig+"point"]
            i0 = f[pre+"OO.ix"].astype(int)
            third = f[pre+"OO.third"]
            for mode in cfg["modes"]:
                expired()
                key = dict(**meta,mode=mode)
                pred = pre+mode+".new."
                s = m[pred+"s"]
                a = m[pred+"alarm"]
                pt = m[pred+"point"]
                area = m[pred+"area"]
                ix = f[pre+mode+".ix"].astype(int)
                field = f[pre+mode+".field"]
                near = field[j[:,None,None],TAB[i0]].astype(float)
                def force(cal):
                    pos = centers((near-cal[:16].mean())/cal[:16].std(),i0,third,56,model)
                    return pos,quality(pos,engine,mask,parts,cache)[0]
                _,oldnorm = force(s0)
                fixed,tail = force(s)
                stages = np.stack([a0&(v0>=.5),a&(v0>=.5),a&(oldnorm>=.5),a&(tail>=.5),a&(area>=.5)]).astype(int)
                effects = np.diff(stages,axis=0)
                np.testing.assert_array_equal(effects.sum(0),stages[-1]-stages[0])
                stable = (ix==i0).all(1)
                np.testing.assert_array_equal(fixed[stable],pt[stable])
                np.testing.assert_array_equal(tail[stable],area[stable])
                record = dict(**key,peak_moved=(~stable[t]).sum(),point_moved=(pt[t]!=pt0[t]).any(1).sum())
                for tag,h in zip(("decision","vh_near","vh_norm","peak","net"),[*effects,effects.sum(0)],strict=True):
                    record[tag+"_up"] = int((h[t]>0).sum())
                    record[tag+"_down"] = int((h[t]<0).sum())
                    record[tag] = h[t].sum()
                counts.append(record)
                for i in t[(stages[0,t]!=stages[-1,t])|np.any(effects[:,t]!=0,axis=0)]:
                    changes.append(dict(**key,id=rows[i]["id"],signed=stages[-1,i]-stages[0,i],kept=kept[i,i0[i]].sum(),
                        support=prop[i],prior=int(a0[i]),alert=int(a[i]),before=v0[i],after=area[i],
                        first=str(i0[i].tolist()),second=str(ix[i].tolist()),prev=str(pt0[i].tolist()),final=str(pt[i].tolist()),
                        decision=effects[0,i],vh_near=effects[1,i],vh_norm=effects[2,i],peak=effects[3,i]))
    return changes,counts,perm


def main():
    summary = parents()[0]
    engine = Review()
    moves,by,perms = [],[],[]
    for job in read(summary)["inputs"][:2]:
        for p in P:
            tr,z,w = inspect(job,summary,p,engine)
            bit = read(job).get("parity")
            if bit is not None:
                for row in tr+z+w:
                    row["parity"]=bit
            moves.extend(tr); by.extend(z); perms.extend(w)
    keys=["k","stop"]+(["parity"] if "parity" in by[0] else [])
    pd.DataFrame(moves).to_csv(OUT/"events.csv",index=False)
    pd.DataFrame(by).drop(columns="product").groupby(keys+["mode"]).sum().to_csv(OUT/"effects.csv")
    if perms:
        x = pd.DataFrame(perms)
        group = keys+["group"]
        x.groupby(group).agg({k:("max" if k.endswith("_max") else "mean" if k=="mean_heat" else "sum")
                                   for k in x if k not in group+["product"]}).to_csv(OUT/"permutation.csv")
    save("summary.json",dict(input=summary,checks=len(by),events=len(moves),permutations=len(perms),review=engine.meta))


if __name__=="__main__":
    main()
