"""DINO58b. Decide whether to continue without the final cutoff."""
import numpy as np
from reexpand.ceiling import ceiling
from reexpand.ceiling_score import main


def lowgate(aligned):
    yield "full",None
    for k in (1,2):
        x=ceiling(aligned,k)
        for r in (1,2,3,4):
            gate=np.sort(x[:16])[r-1]
            # min(raw, -4) is a sentinel below any finite cosine dissimilarity.
            # min(raw, +4) always gives raw. No later cutoff can be less than -4.
            yield f"top{k}.rank{r}",np.where(x>gate,4.,-4.)


if __name__=="__main__":
    main(lowgate,False,"DINO58b","Stop at or below the r-th smallest T16 B3 score. Use -4 for a stopped item, raw B11 otherwise.")
