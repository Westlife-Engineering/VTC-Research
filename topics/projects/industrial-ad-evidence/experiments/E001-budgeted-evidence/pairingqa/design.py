"""MU pilot reduces the common option list to its two annotated answers, identical for both images."""
from string import ascii_uppercase as ABC
from identical.count import split

ARMS=('mean','full')
SETUPS=('X','Y','XY','YX','XX','YY')
SINGLE='Answer the question about this image. Give only the letter A or B.'
DUAL=('Answer the same question about both images. Each option applies to exactly one image. '
      'Give the two different option letters in image order, separated by a comma. No explanation.')

def derive(d,rs):
    stem=[];words=[]
    for qid,r in zip(d['questions'],rs,strict=True):
        q,=[a for a in r['questions'] if a['id']==qid]
        s,options,name=split(q)
        assert sorted(options)==sorted(d['views'][0]['options'])
        stem.append(s);words.append(name)
    assert stem[0]==stem[1] and words[0]!=words[1]
    for g in d['views']:
        assert [g['options'][ABC.index(x)] for x in g['targets']]==words
    return stem[0],words

def question(stem,words,rev):
    a,b=words[::-1] if rev else words
    return stem+f'A. {a}\nB. {b}\n'

MAPPING=('Choose the complete assignment that answers the question for both images.\n'
         'A. First image: X. Second image: Y.\n'
         'B. First image: Y. Second image: X.\n'
         'Give only the letter A or B.')

def mapped(stem,words,rev):
    a,b=words[::-1] if rev else words
    return stem+f'X. {a}\nY. {b}\n'

def turns(images,body,mapping=False):
    def txt(t):return dict(type='text',text=t)
    content=[]
    for i,im in enumerate(images):
        if len(images)==2:content.append(txt(('First','Second')[i]+' image: '))
        content.append(dict(type='image',image=im))
    content.append(txt('\n'+body+(MAPPING if mapping else SINGLE if len(images)==1 else DUAL)))
    return [dict(role='user',content=content)]
