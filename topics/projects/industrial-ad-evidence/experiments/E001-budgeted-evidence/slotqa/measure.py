"""OC01. Score the five verified states. Refuse to infer missing slot fields."""
from slotqa.design import STATES,WORDS

KEYS=dict(count='012',upper='FTE',lower='FTE',above='FTN',action='ABCDE',reverse='ABCDE')

def parse(k,a):
    s=a['raw'].strip()
    if a['stop']!='eos' or len(s)!=1 or s not in KEYS[k]:return '?'
    return 'EDCBA'['ABCDE'.index(s)] if k=='reverse' else s

def derive(v):
    if v not in STATES:return '?'
    return 'ABCDE'[STATES.index(v)]

def gold(v):
    assert v in STATES
    return dict(count=str(2-v.count('E')),upper=v[0],lower=v[1],above='N' if 'E' in v else v[0],
                action=derive(v),reverse=derive(v))

def ranking(ans,k,x,y):
    if k=='reverse':
        return ranking_raw(ans,k,'EDCBA'['ABCDE'.index(x)],'EDCBA'['ABCDE'.index(y)])
    return ranking_raw(ans,k,x,y)

def ranking_raw(ans,k,x,y):
    s=ans[k]['scores']
    return s[WORDS.index(x)]-s[WORDS.index(y)]

def evaluate(ans,truth,language):
    g=gold(truth)
    pred={k:parse(k,a) for k,a in ans.items()}
    state=pred['upper']+pred['lower']
    op=derive(state)
    flags={k:int(pred[k]==g[k]) for k in g}
    text={k:parse(k,a) for k,a in language.get(state,{}).items()}
    flags.update(valid=int(op!='?'),fields=int(state==truth),
            presence=int('?' not in state and all((x=='E')==(y=='E') for x,y in zip(state,truth))),
            both_actions=flags['action']*flags['reverse'],
            consistent=int(pred['action']!='?' and pred['action']==pred['reverse']),
            text_action=int(text.get('action')==g['action']),text_reverse=int(text.get('reverse')==g['action']),
            derived_direct=int(op!='?' and op==pred['action']),
            correct_fields_wrong_action=int(op==g['action'] and pred['action']!=op),
            wrong_fields_correct_action=int(op!=g['action'] and pred['action']==g['action']),
            format_errors=sum(a=='?' for a in pred.values()))
    return state,pred,flags
