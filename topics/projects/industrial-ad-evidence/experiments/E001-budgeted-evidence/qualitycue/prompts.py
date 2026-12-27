"""OZ01. Change side, mention order and direction separately."""

from qualitycue.layout import SIDES


def prompts():
    qs = {str(i):f"Read the three-digit code on the {s} white label. Write just its three digits."
          for i,s in enumerate(SIDES)}
    tail = " Write just its three digits."
    ask = "Read the code on the more reliable white label."
    qs["bare"] = ask+tail
    for order in (0,1):
        for kind,side in [("neutral",None),("quality",0),("quality",1)]:
            tags = ["unknown","unknown"] if side is None else ["original","compressed"][::1-2*side]
            info = "Image quality report. "+" ".join(
                f"{SIDES[j].title()} label: {tags[j]}." for j in (order,1-order))+" "
            if kind=="neutral":
                qs[f"neutral{order}"] = info+ask+tail
            else:
                qs[f"trust{order}{side}"] = info+ask+tail
                qs[f"reverse{order}{side}"] = info+ask.replace("more reliable","less reliable")+tail
                qs[f"literal{order}{side}"] = info+ask.replace("more reliable","original")+tail
                num = "Distinct visual tokens per label after compression. "+" ".join(
                    f"{SIDES[j].title()} label: {4 if side==j else 1} of 4." for j in (order,1-order))+" "
                qs[f"number{order}{side}"] = num+ask+tail
    assert len(set(qs.values()))==len(qs)==21
    return qs
