"""PE00. Check OG imagery and its ordering before fixing locations."""
from PIL import Image
from amend.anticipate import panel, K, SEED
from amend.panel import SETS
from common import OUT, read_jsonl, parent_file, save, sha
from multitask.panel import rgb
from scorecard import parents, read


def base(row):
    return rgb(row).resize((392,392), Image.Resampling.BICUBIC)


def main():
    uid, = parents()
    rows = panel()[:-1]
    info = read(uid)
    assert info["model"]=="3B" and info["seed"]==SEED and info["k"]==K==4
    ref = read_jsonl(parent_file(uid,"normals.jsonl"))
    assert ref[-1]["source"]=="gray" and len(rows)==K*len(SETS)
    board = Image.new("RGB",(4*180,len(SETS)*180))
    for i,(r,u) in enumerate(zip(rows,ref[:-1],strict=True)):
        assert r["source"]==u["source"]==list(SETS)[i//K] and r["sha256"]==u["sha256"]
        im = base(r)
        board.paste(im.resize((180,180)),(i%K*180,i//K*180))
        r["resized"] = sha(im.tobytes())
    assert len({r["resized"] for r in rows})==len(rows)
    board.save(OUT/"board.jpg",quality=94)
    save("summary.json",dict(inputs=[uid],rows=rows,seed=SEED,k=K))


if __name__=="__main__":
    main()
