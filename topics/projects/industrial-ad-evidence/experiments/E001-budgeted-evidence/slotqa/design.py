"""OC01. Two fixed slots and five reachable states, independent of product color."""
from itertools import product
from common import sha,parent_file,read_jsonl
from locofields.data import SAFE
from scorecard import read

WORDS=tuple('012ABCDEFTN')
METHODS=('full','mean','body')
RULE=('The required arrangement is a fruit picture sticker at the upper site and a text sticker '
      'at the lower site. Keep correctly placed stickers. Choose the smallest repair. ')
OPTIONS=('leave unchanged','add the fruit sticker only','add the text sticker only',
         'add both stickers','swap the two stickers')
STATES=('FT','ET','FE','EE','TF')
ALL=tuple(''.join(x) for x in product('FTE',repeat=2))
CAP=10

def repair(reverse=False):
    opts=OPTIONS[::-1] if reverse else OPTIONS
    return RULE+' '.join(f'{k}: {u}.' for k,u in zip('ABCDE',opts))+' Reply with one letter only.'

def questions():
    slots=('Consider two sticker sites on the bottle: one near the middle of the bottle and one near the base. '
           'What is at the {} site? F for a fruit picture sticker, T for a text sticker, E for no sticker. '
           'Reply with one letter only.')
    return dict(count='How many stickers are on the bottle? Reply with one digit only.',
        upper=slots.format('upper (middle)'),lower=slots.format('lower (base)'),
        above=('Which sticker is above the other on this bottle? F if the fruit picture is above the text, '
               'T if the text is above the fruit picture, N if fewer than two stickers are present. Reply with one letter only.'),
        action=repair(),reverse=repair(True))

def report(state):
    names=dict(F='a fruit picture sticker',T='a text sticker',E='no sticker')
    return f'Upper site: {names[state[0]]}. Lower site: {names[state[1]]}. '

def panel(uid):
    p=parent_file(uid,'queries.jsonl')
    assert sha(p.read_bytes())==read(uid)['queries']
    rr=read_jsonl(p)
    assert len(rr)==len({r['ticket'] for r in rr})==60
    assert all(set(r)==set(SAFE) and r['category']=='juice_bottle' for r in rr)
    return rr
