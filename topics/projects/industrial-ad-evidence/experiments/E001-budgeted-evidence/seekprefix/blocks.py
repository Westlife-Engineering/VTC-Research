"""D61b. Same unlabelled service replies, compiled into non-overlapping 8 by 8 tiles."""
import numpy as np
from common import OUT,parent_file,read_jsonl,save,sha,expired
from scorecard import parents,read
from seekprefix.plan import K,ORDER,expand

NAMES=("mixed","high11","either11","random","point1","point2","zoom","scatterzoom")


def tiles(seq):
    y,x=np.divmod(seq,1024)
    tile=(y//8)*128+x//8
    _,idx=np.unique(tile,return_index=True)
    first=tile[np.sort(idx)]
    assert len(first)>=32
    return first


def join(prefix,seq):
    block=np.r_[prefix,seq[~np.isin(seq,prefix,assume_unique=True)]][:32]
    assert len(np.unique(block))==32
    return block


def main():
    lock,time=parents()[:2]
    info=read(lock,"ids.json")
    query={v["id"]:v for v in read_jsonl(parent_file(time,"latency.jsonl"))
           if v["arm"]=="mixed" and v["phase"]=="forward"}
    with np.load(parent_file(lock,"plans.npz")) as f:
        all_pixels=f["pixels"]
    offset=np.arange(8)[:,None]*1024+np.arange(8)[None,:]
    grid=np.full((len(info),len(NAMES),32),-1,np.int32)
    rank=[]
    for i,row in enumerate(info):
        expired()
        item=query[row["id"]]
        assert item["early"]==row["early"]
        z1,z2=item["first"]
        gap=(z1//20-z2//20)**2+(z1%20-z2%20)**2
        rank.append(dict(id=row["id"],score=item["head"],distance=gap))
        if not row["flag"]:
            continue
        xy=all_pixels[i]
        low,high,either=[tiles(x) for x in xy[:3]]
        original,singles=expand(item)
        assert np.array_equal(xy[0],original)
        seed=int(sha(("D61b/"+row["id"]).encode())[:16],16)
        shuffled=np.random.default_rng(seed).permutation(low[:32])
        orders=[low[:32],high[:32],either[:32],shuffled,
                *[join(low[:8],tiles(x)) for x in singles],join(low[:8],high),join(shuffled[:8],high)]
        grid[i]=np.stack(orders)
    assert (grid>=0).sum()==237*len(NAMES)*32
    np.savez_compressed(OUT/"grid.npz",tile=grid)
    save("ranking.json",rank)
    save("summary.json",dict(inputs=parents(),plan=lock,orders=NAMES,tile=8,alerts=237))


if __name__=="__main__":
    main()
