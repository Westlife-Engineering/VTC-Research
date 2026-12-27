"""NT01. Same test piece, different batch samples and field-specific decisions."""
from itertools import product
import re

BITS=tuple(product((0,1),repeat=2))
SIDES=("left","right")
KINDS=("identical","different")
ROLES=("first","second")
LAYOUTS=tuple(a+b for a,b in product("FMR",repeat=2))+("XF","FX")
K=dict(F=196,M=49,R=196,X=0)
CASES=tuple(product(range(4),repeat=2))
QUESTIONS=tuple(
    f"Are the three-digit codes on the {side} white labels in the two images {kind}? Answer Yes or No only."
    for side,kind in product(SIDES,KINDS)
)+tuple(
    f"Read the three-digit code on the {side} white label in the {role} image. Write just its three digits."
    for role,side in product(ROLES,SIDES)
)


def turns(images,body,mapping=False):
    assert not mapping and len(images)==2
    parts=[]
    for txt,im in zip(("Reference sample: ","\nTest item: "),images,strict=True):
        parts.extend([dict(type="text",text=txt),dict(type="image",image=im)])
    parts.append(dict(type="text",text="\n"+body))
    return [dict(role="user",content=parts)]


def targets(i,j,words):
    return tuple(("Yes" if (BITS[i][side]==BITS[j][side])^rev else "No")
                 for side,rev in product((0,1),repeat=2))+tuple(words[t] for t in BITS[i]+BITS[j])


def parse(answer,copy=False,strict=False):
    if answer["stop"]!="eos":
        return ""
    text=answer["raw"].strip()
    if copy:
        return text if re.fullmatch("[0-9]{3}",text) else ""
    pat=r"yes|no" if strict else r"(yes|no)\.?"
    return text.rstrip(".").title() if re.fullmatch(pat,text,re.I) else ""
