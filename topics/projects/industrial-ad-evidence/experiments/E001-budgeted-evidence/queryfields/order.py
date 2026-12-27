"""OK03. Fixed index bijections. A row here is a run of 16 queries."""
from common import parent_file,read_jsonl,sha
from scorecard import read


def layout():
    def order(fn):
        return [16*i+j for i,j in (fn(*divmod(k,16)) for k in range(64))]
    return dict(q64=order(lambda i,j:(i,j)),
        reverse64=order(lambda i,j:(3-i,15-j)),
        rows=order(lambda i,j:(3-i,j)),
        cols=order(lambda i,j:(i,15-j)),
        roll8=order(lambda i,j:(i,(j+8)%16)),
        roll4=order(lambda i,j:(i,8*(j//8)+(j+4)%8)))


def sample(panel):
    f = parent_file(panel,"labels.jsonl")
    assert sha(f.read_bytes())==read(panel)["labels"]
    labels = [x for x in read_jsonl(f) if x["order"]==0]
    assert len(labels)==24 and len({r["ticket"] for r in labels})==24
    return labels
