"""Cross which photo receives each label with which label appears first in the answer list."""
from itertools import product
from semanticpair.cards import COLOUR,TEMP

ALPHABETS = {"AB":("A","B"),"LR":("Left","Right"),"12":("1","2")}
POLAR = {"p":1,"m":-1}
CONDITIONS = tuple(".".join(t) for t in product(ALPHABETS,POLAR,("p","m","x")))


def instruction(word,condition):
    abc,head,listing = condition.split(".")
    labels = ALPHABETS[abc]
    one,two = labels[::POLAR[head]]
    options = (" or ".join(labels[::POLAR[listing]]) if listing!="x" else
               {"AB":"the patch letter","LR":"the patch name","12":"the patch number"}[abc])
    return dict(first=one+" patch:\n",second="\n"+two+" patch:\n",
        question="\nWhich surface patch looks more "+word+"? Respond with "+options+" only.")


def definitions(words=COLOUR,conditions=CONDITIONS):
    return {w+"."+c:instruction(w,c) for w in words for c in conditions}
