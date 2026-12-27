"""NS01 fixed bilingual prompts, counted in separate batch rows."""
from collections import Counter
from transformers import AutoTokenizer
from common import parent_file,read_jsonl,save,sha
from contrast.assets import directory
from engine import WEIGHTS
from fruitqa.design import qa,images,design,NUMERIC,RECORD,WORDS
from scorecard import parents,read,table

KEYS=NUMERIC+RECORD
ARMS=('full','mean','post','visual','both')
SOURCES=('EA','ZA','EB','ZB')
TAIL='mixed'

def prompts():
    ea=[qa()[k] for k in KEYS]
    ca='早餐盒里可能有整颗油桃和整颗橘子。忽略谷物、坚果、配料和果干。'
    za=[ca+x+'只答一个数字。' for x in ('盒里有几颗完整的油桃？','盒里有几颗完整的橘子？','盒里一共有几颗完整的水果？')]
    za+=[ca+'先数整颗'+x+'，再数整颗'+y+'。只写两个数字，空格隔开，没有的写0。' for x,y in [('油桃','橘子'),('橘子','油桃')]]
    cb='This breakfast box may hold whole nectarines and whole tangerines. Skip cereal, nuts, toppings and dried fruit. '
    eb=[cb+'Count '+x+' in the box. Give only one digit.' for x in ('whole nectarines','whole tangerines','all whole fruits')]
    eb+=[cb+'Give whole '+x+' and whole '+y+' counts in that order. Use two digits with a space between, 0 if absent.'
        for x,y in [('nectarine','tangerine'),('tangerine','nectarine')]]
    cc='早餐盒可能装有整颗油桃和整颗橘子。谷物、坚果、配料和果干不计。'
    zb=[cc+'数一数盒中'+x+'的个数。仅写一位数字。' for x in ('整颗油桃','整颗橘子','所有完整水果')]
    zb+=[cc+'依次报出整颗'+x+'和整颗'+y+'的数量。用空格分开两个数字，缺的填0。' for x,y in [('油桃','橘子'),('橘子','油桃')]]
    return dict(zip(SOURCES,(ea,za,eb,zb),strict=True))

def form(letter):
    z=prompts()
    return z['E'+letter]+z['Z'+letter]+[qa()[TAIL]]

def main():
    ids=parents()
    h=read(ids[0])
    assert h['inputs'][0]==ids[1]
    rows=images(ids[0])
    q,d,_=design(ids[1])
    assert q==rows and len(q)==19 and len({x['ticket'] for x in q})==19
    locked=read_jsonl(parent_file(ids[0],'targets.jsonl'))
    assert all({**t,'qty':list(t['qty'])}==old for t,old in zip(d,locked,strict=True))
    assert Counter(sum(r['qty']) for r in d)=={0:2,1:2,2:4,3:9,4:2}
    sizes=[]
    for model,path in [('3B',WEIGHTS),('7B',directory('7B'))]:
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        seq=[tok.encode(x,add_special_tokens=False) for x in WORDS]
        assert all(len(t)==1 for t in seq)
        for s in SOURCES:
            n=[len(tok.encode(x,add_special_tokens=False)) for x in prompts()[s]]
            sizes.append(dict(model=model,version=s,**dict(zip(KEYS,n,strict=True)),tail=len(tok.encode(qa()[TAIL],add_special_tokens=False))))
    table('length.csv',sizes)
    save('summary.json',dict(inputs=ids,questions=prompts(),tail=qa()[TAIL],keys=KEYS,arms=ARMS,n=len(rows),panel=ids[0],digest=h['digest']))
if __name__=='__main__':main()
