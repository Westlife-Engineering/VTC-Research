"""RJ01. Permute the work order, reverse its row order independently."""
from itertools import permutations, product

COLOR = dict(W='creamy white', R='dark red', Y='golden yellow')
FRUIT = dict(B='banana', C='cherry', O='orange')
WORDS = ''.join(COLOR)+''.join(FRUIT)+'K'
RULES = tuple(''.join(t) for t in permutations(FRUIT))
CASES = tuple(''.join(t) for t in product(COLOR,FRUIT))
ARMS = ('full','mean','center')
SUFFIX = ' Reply with one letter only.'
OPTIONS = 'B for banana, C for cherry, O for orange.'
CAP = 6

def required(color, rule):
    return rule[list(COLOR).index(color)]

def repair(icon, target):
    return '?' if '?' in (icon,target) else 'K' if icon==target else target

def order(rule, rev):
    spec = [c+' liquid -> '+FRUIT[t]+' sticker' for c,t in zip(COLOR.values(),rule)]
    return 'Use this batch specification even if unusual:\n' + '\n'.join(spec[::-1] if rev else spec)+'\n'

def questions():
    q = dict(liquid=('What color is the liquid inside this bottle? Ignore the label. '
                    'W for creamy white, R for dark red, Y for golden yellow.'+SUFFIX),
             icon='Which fruit icon is printed on this bottle sticker? Ignore the liquid. '+OPTIONS+SUFFIX)
    for rule in RULES:
        for rev in (0,1):
            key = rule+str(rev)
            spec = order(rule,rev)
            q['action'+key] = (spec+'Keep the current fruit sticker ONLY if it matches the required sticker '
                               'for the liquid color. Otherwise replace it with the required sticker. '
                               'Choose the action: K for keep, or replace with '+OPTIONS+SUFFIX)
            q['target'+key] = (spec+'Which sticker is required by the liquid color, ignoring the current sticker? '
                               +OPTIONS+SUFFIX)
    return q

def record(case):
    c,f=case
    return f'Liquid color: {COLOR[c]}. Current fruit sticker: {FRUIT[f]}.\n'
