"""OI01. Do not turn availability of paired endpoints into an imputation rule."""
import re
from common import sha

def parse(k,a,period):
    if a['stop']!='eos':return None
    text=a['raw'].strip().lower()
    if period and text.endswith('.'):text=text[:-1]
    if k=='color':
        return text if re.fullmatch('[a-z]+',text) else None
    if k=='record':
        m=re.fullmatch('([a-z]+) ([0-9]) ([0-9])',text)
        return [m[1],int(m[2]),int(m[3])] if m else None
    return int(text) if re.fullmatch('[0-9]',text) else None

def canon(answers,mirror,period=False):
    ans={k:parse(k,a,period) for k,a in answers.items()}
    if mirror:
        ans['left'],ans['right']=ans['right'],ans['left']
        ans['L'],ans['R']=ans['R'],ans['L']
        if ans['record'] is not None:
            ans['record'][1:]=ans['record'][1:][::-1]
    return ans

def scores(pred,y):
    t=[y['color'],y['left'],y['right']]
    c=pred['color']
    l,r=pred['left'],pred['right']
    pair=int([l,r]==t[1:])
    n=int(pred['L']==y['L'] and pred['R']==y['R'])
    rec=pred['record']
    return dict(color=int(c==t[0]),n_left=int(pred['L']==y['L']),n_right=int(pred['R']==y['R']),
         counts=n,left=int(l==t[1]),right=int(r==t[2]),pair=pair,same=int(l is not None and l==r),
         opposite=int([r,l]==t[1:]),with_color=pair*int(c==t[0]),all5=pair*int(c==t[0])*n,
         valid5=int(all(pred[k] is not None for k in ('color','L','R','left','right'))),
         valid_record=int(rec is not None),record_color=int(rec is not None and rec[0]==t[0]),
         record_pair=int(rec is not None and rec[1:]==t[1:]),record=int(rec==t),
         repeat=int(rec==[c,l,r]),validpos=int(l is not None and r is not None and
            1<=l<=y['L'] and 1<=r<=y['R']))

def desc_id(answer):
    return sha(('OI01v1/'+answer['raw'].strip()).encode())

def orientation(native,mirror,left,right):
    assert left!=right
    def contrast(a):
        x,y=a['left']['scores'],a['right']['scores']
        return (x[left]-x[right])+(y[right]-y[left])
    d=contrast(native)
    e=contrast(mirror)
    return dict(original=int(d>0),mirrored=int(e<0),both=int(d>0 and e<0),
                correct_direction=int(d>e),tie=int(d==e),delta=(d-e)/2)
