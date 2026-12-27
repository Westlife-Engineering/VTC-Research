"""Oracle diagnostic of changes common to the two images in each option order."""
import numpy as np


def split_delta(x, ref):
    assert x.shape==ref.shape==(2,2,4)
    delta = x-ref
    delta = delta-delta.mean(-1,keepdims=True)
    common = np.broadcast_to(delta.mean(0,keepdims=True),delta.shape)
    contrast = delta-common
    assert np.abs((contrast*common).sum())<1e-8
    return common,contrast


def choice(x, tokens):
    # Match full-vocabulary argmax's tie order, inside the restricted candidate set.
    ids = np.array(tokens[:4])
    return np.where(x==x.max(-1,keepdims=True),ids,ids.max()+1).min(-1)


def oracle(cases,tokens,arms):
    def scores(a):
        return np.asarray([c["arms"][a]["scores"] for c in cases],dtype=float)[:,:,:4]
    base = scores("full")
    ref = choice(base,tokens)
    rows = {}
    for a in arms:
        x = scores(a)
        top = choice(x,tokens)
        observed = np.asarray([c["arms"][a]["top"] for c in cases])
        assert np.all((top==observed)|~np.isin(observed,tokens[:4]))
        common,contrast = split_delta(x,base)
        no_common = choice(x-common,tokens)
        no_contrast = choice(x-contrast,tokens)
        changed = top!=ref
        rows[a] = dict(common_sq=(common**2).sum(),contrast_sq=(contrast**2).sum(),
                       changed=changed.sum(),restored_common=((no_common==ref)&changed).sum(),
                       restored_contrast=((no_contrast==ref)&changed).sum(),
                       induced_common=((no_common!=ref)&~changed).sum(),
                       induced_contrast=((no_contrast!=ref)&~changed).sum())
    return rows


def summarize(group,arms):
    for a in arms:
        vals = {k:sum(row[a][k] for row in group) for k in group[0][a]}
        c = vals.pop("common_sq")
        s = vals.pop("contrast_sq")
        yield dict(arm=a,pairs=len(group),n=4*len(group),common_rms=np.sqrt(c/16/len(group)),
                   contrast_rms=np.sqrt(s/16/len(group)),common_share=c/(c+s) if c+s else "",**vals)
