"""PP01. Exchange a pair of slots, or change just one image within a slot."""
from collections import defaultdict
from statistics import mean
from batchisolate.mask import MODES
from batchlogic.design import RECORDS, parse, edges, truth, RULES
from batchlogic.swap import ORDERS, ARMS
from common import save
from scorecard import parents, read, table
from temporalqa.freeze import COLORS, restore


def digit(y):
    return parse(y, digit=True)


def margin(y):
    return y["scores"][4] - y["scores"][3]


def gain(pairs):
    return dict(n=len(pairs), before=sum(u for u,v in pairs), after=sum(v for u,v in pairs),
                gain=sum(v and not u for u,v in pairs), loss=sum(u and not v for u,v in pairs))


def movement(panel):
    vs = defaultdict(list)
    for (c,r),o in panel.items():
        for order in ORDERS[1:]:
            for i,k in enumerate(order):
                j = int(k)-1
                role = "stay" if i == j else ("enter" if i == 1 else "leave")
                for s in (order,"both"):
                    vs[s,role,r[j]].append((o["123"][j], o[order][i]))
    for (s,role,n),items in sorted(vs.items()):
        yield dict(order=s, move=role, stickers=n, **gain([(digit(x)==n,digit(y)==n) for x,y in items]),
                   change=sum(digit(x)!=digit(y) for x,y in items),
                   delta2=round(mean(margin(y)-margin(x) for x,y in items),4))


def compare(panel, control):
    vs = defaultdict(list)
    for (c,r),o in panel.items():
        for order in ORDERS:
            for j,k in enumerate(order):
                n = r[int(k)-1]
                for s in (order,"all"):
                    vs[s,j+1,n].append((control[c,r][order][j], o[order][j]))
    for (s,j,n),items in sorted(vs.items()):
        yield dict(order=s, position=j, stickers=n, **gain([(digit(x)==n,digit(y)==n) for x,y in items]),
                   valid=sum(digit(y) is not None for x,y in items),
                   delta2=round(mean(margin(y)-margin(x) for x,y in items),4))


def replace(panel):
    vs = defaultdict(list)
    for c in COLORS:
        for x,y,i in edges():
            for order in ORDERS:
                changed = order.index(str(i+1))
                for j,k in enumerate(order):
                    which = "self" if j == changed else ("earlier" if changed < j else "later")
                    u, v = panel[c,x][order][j],panel[c,y][order][j]
                    for s in (order,"all"):
                        for position in (str(j+1),"all"):
                            vs[s,position,which].append((u,v,x[int(k)-1],y[int(k)-1]))
    for (order,j,changed),items in sorted(vs.items()):
        delta = [margin(v)-margin(u) for u,v,x,y in items]
        yield dict(order=order, asked=j, replaced=changed, n=len(items),
                   change=sum(digit(u)!=digit(v) for u,v,x,y in items),
                   both=sum(digit(u)==x and digit(v)==y for u,v,x,y in items),
                   up=sum(d>0 for d in delta), down=sum(d<0 for d in delta),
                   delta2=round(mean(delta),4), abs_delta2=round(mean(map(abs,delta)),4))


def clauses(answers, ref):
    flips, stable, items = [], [], []
    for c in COLORS:
        for x in RECORDS:
            for k in RULES:
                g = truth(x)[k]
                items.append((ref[c,x][k]==g, answers[c,x][k]==g))
        for x,y,i in edges():
            for k in RULES:
                gx,gy = truth(x)[k],truth(y)[k]
                if gx != gy:
                    flips.append(tuple(d[c,x][k]==gx and d[c,y][k]==gy for d in (ref,answers)))
                else:
                    stable.append(answers[c,x][k]!=answers[c,y][k])
    return dict(**gain(items), **{"flip_"+k:v for k,v in gain(flips).items()},
                stable=len(stable), drift=sum(stable),
                valid=sum(v is not None for row in answers.values() for v in row.values()))


def records(panel):
    return {key:truth("".join(digit(y) or "?" for y in o["123"])) for key,o in panel.items()}


def panels(freeze,swap,uid):
    targets = restore(freeze,"targets")
    prior = restore(swap,"outputs")
    data = restore(uid,"outputs")
    assert read(uid)["inputs"][4] == swap and read(uid)["inputs"][0] == freeze
    panels = defaultdict(dict)
    for t,old,row in zip(targets,prior,data,strict=True):
        assert t["key"] == row["key"] == old["key"]
        for a in ARMS:
            o = row["outputs"][a]
            assert all(o[s]["joint"] == old["outputs"][a][s] for s in ORDERS)
            for m in MODES:
                panels[a,m][t["color"],t["record"]] = {s:o[s][m] for s in ORDERS}
    assert len(data) == 24 and all(set(p)=={(c,r) for c in COLORS for r in RECORDS} for p in panels.values())
    return panels


def main():
    ids = parents()
    data = panels(*ids[:3])
    summaries = defaultdict(list)
    for (a,m),panel in data.items():
        base = data[a,"joint"]
        for name, rows in (("moves",movement(panel)),("paired",compare(panel,base)),("edges",replace(panel)),
                           ("index",[clauses(records(panel), records(base))])):
            summaries[name].extend(dict(arm=a,mode=m,**row) for row in rows)
    for name, rows in summaries.items():
        table(name+".csv",rows)
    save("summary.json",dict(inputs=ids, n=24, tables={k:len(v) for k,v in summaries.items()}))


if __name__ == "__main__":
    main()
