"""RJ02. Identical tables, symmetric actions and explicit binary judgments."""
from juicerule.design import RULES, SUFFIX, order, questions

ACTIONS=dict(K='Keep the current sticker', B='Replace with a banana sticker',
             C='Replace with a cherry sticker', O='Replace with an orange sticker')
POSITIONS=dict(first='KBCO',last='BCOK')
ARMS=('full','mean')
WORDS='ABCDYN'

def prompts():
    q={}
    original=questions()
    for r in RULES:
        prefix=original['action'+r+'0'].split('Choose the action:')[0]
        for tag,seq in POSITIONS.items():
            opts=' '.join(f'{a}. {ACTIONS[b]}.' for a,b in zip('ABCD',seq))
            q[tag+r]=prefix+'Choose the action: '+opts+SUFFIX
        for key,verb in [('keep','kept'),('replace','replaced')]:
            q[key+r]=order(r,0)+f'Should the current fruit sticker be {verb} according to the liquid color rule? Y for yes, N for no.'+SUFFIX
    return q

def interpret(key,answer):
    v=answer['raw'].strip()
    if len(v)!=1 or answer['stop']!='eos':
        return '?'
    if key in POSITIONS:
        return POSITIONS[key]['ABCD'.index(v)] if v in 'ABCD' else '?'
    if v not in 'YN':
        return '?'
    return 'K' if (key=='keep')==(v=='Y') else 'X'

if __name__=='__main__':
    from juicerule.infer import main
    main(ARMS,WORDS,prompts)
