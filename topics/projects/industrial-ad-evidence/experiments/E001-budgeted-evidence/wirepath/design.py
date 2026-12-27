"""OI01. No answer candidates or terminal labels enter prompts or visual layouts."""
import torch
from attentionqa.mass import representation
from common import parent_file,read_jsonl,sha
from locofields.data import SAFE
from scorecard import read

WORDS=tuple('0123456789')
MASKS={'ends':(1,2,3,10,11,12),'middle':tuple(range(4,10)),
       'left':tuple(range(6)),'right':tuple(range(8,14))}
VIEWS={'native':('full','mean','ends','middle','left','right'),'mirror':('full','ends'),'strip':('full',)}
CAP=12
FREE_CAP=48
FREE=('Briefly describe how the wire connects the two connectors in the picture. Include its color '
      'and the port numbers at both ends, counting from the top on each side starting at one.')
QUESTIONS={
 'color':'What color is the insulated wire running between the two connectors? Reply with one color word.',
 'L':'How many ports does the left connector have? Count all its orange levers. Reply with one digit.',
 'R':'How many ports does the right connector have? Count all its orange levers. Reply with one digit.',
 'left':'On the left connector, which port is the wire plugged into? Count the orange levers from the top starting at one. Reply with one digit.',
 'right':'On the right connector, which port is the wire plugged into? Count the orange levers from the top starting at one. Reply with one digit.',
 'record':('Read the wire color and the number of the occupied port at each end. Number the ports from the top starting at one on each connector. '
           'Write only the wire color, left port number and right port number in that order, separated by spaces.')}

def panel(uid):
    p=parent_file(uid,'queries.jsonl')
    assert sha(p.read_bytes())==read(uid)['queries']
    rows=read_jsonl(p)
    assert len(rows)==25 and len({r['ticket'] for r in rows})==25
    assert all(set(r)==set(SAFE) and r['category']=='splicing_connectors' for r in rows)
    return rows

def spatial(v,m):
    if m not in MASKS:return representation(v,m)
    ix=torch.arange(196,device=v.device).reshape(14,14)[3:11,MASKS[m]].reshape(-1)
    return v[ix],ix
