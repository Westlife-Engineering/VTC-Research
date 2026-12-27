from transformers import AutoTokenizer
from common import save
from contrast.assets import directory
from reporttime.design import A,B,STEM,WORDS,prompt
from unprompted.lock import jobs,subset
from scorecard import parents,read

def main():
    ids = parents()
    rows = jobs(ids[0])
    assert rows == subset(read(ids[0])["inputs"][0])
    tok=AutoTokenizer.from_pretrained(directory("7B"),local_files_only=True)
    def enc(s):
        return tok.encode(s,add_special_tokens=False)
    lens=[len(enc(t)) for t in (A,B,STEM)]
    print(lens)
    print([tok.convert_ids_to_tokens(enc(t)) for t in (A,B,STEM)])
    for t in ("",A,B):
        assert enc(t+STEM)==enc(t)+enc(STEM)
    for w in WORDS:
        assert len(enc(w))==1 and enc(STEM+w)==enc(STEM)+enc(w)
    save("summary.json",dict(inputs=ids,rows=len(rows),lengths=lens,words=[enc(w) for w in WORDS],
         prompts={r["category"]:[prompt(r["category"],f) for f in (True,False)] for r in rows}))

if __name__=="__main__":
    main()
