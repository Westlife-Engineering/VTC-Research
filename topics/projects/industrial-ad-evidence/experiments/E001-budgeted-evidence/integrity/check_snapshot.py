"""Q14b. Verify actual Run snapshots against digests and compare allocated source-file blocks."""
import json
import stat
from pathlib import Path

from common import OUT,expired,save,sha,parent_file
from dispatch import ROOT
from scorecard import parents,table


def scan(folder,readonly,prior):
    sources = json.loads((folder/"source.json").read_bytes())
    sizes = dict(files=0,logical=0,blocks=0,same_hash=0,shared=0,shared_blocks=0)
    index = {}
    for k,h in sources.items():
        expired()
        path = folder/"source"/k
        st = path.lstat()
        assert stat.S_ISREG(st.st_mode) and sha(path.read_bytes())==h
        if readonly:
            assert stat.S_IMODE(st.st_mode)==0o400
        size = st.st_blocks*512
        entry = (h,st.st_dev,st.st_ino)
        if k in prior:
            sizes["same_hash"]+=int(h==prior[k][0])
            if entry==prior[k]:
                sizes["shared"]+=1
                sizes["shared_blocks"]+=size
        index[k] = entry
        sizes["files"]+=1
        sizes["logical"]+=st.st_size
        sizes["blocks"]+=size
    if readonly:
        meta = json.loads((folder/"source-storage.json").read_bytes())
        assert sum(meta["files"].values())==len(sources) and not meta["files"].get("bypass")
        assert sum(meta["logical_bytes"].values())==sizes["logical"]
    return sizes,index


def main():
    ids = parents()
    old = ROOT/"runs"/ids[0]
    current = json.loads((OUT/"config.json").read_bytes())
    assert current["manifest_sha256"]==json.loads(parent_file(ids[0],"config.json").read_bytes())["manifest_sha256"]
    assert current["source"]==sha((OUT/"source.json").read_bytes())
    a,idx = scan(old,(old/"source-storage.json").exists(),{})
    b,_ = scan(OUT,True,idx)
    assert b["files"]>0 and b["same_hash"]>0
    table("storage.csv",[dict(version="prior",**a),dict(version="current",**b)])
    save("summary.json",dict(inputs=ids,prior=a,current=b,
                            storage=json.loads((OUT/"source-storage.json").read_bytes()),
                            unit="bytes per source path, data blocks exclude directories and metadata"))


if __name__=="__main__":
    main()
