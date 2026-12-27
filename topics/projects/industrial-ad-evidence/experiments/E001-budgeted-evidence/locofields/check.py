"""NO00 verification. Reject mismatched identities. q004 can be vague or absent."""
from collections import Counter
from pathlib import Path
from io import BytesIO
import re,runpy
from PIL import Image
from scipy import ndimage
import numpy as np
from common import sha,expired,save
from identical.count import split
from locofields.data import fields,queries,index,load_rgb
from locofields.freeze import attributes,dump
from multitask.release import BOX,D,load
from scorecard import parents,read,table

def direction(name,text):
    """Only a polarity screen, not a semantic description accuracy metric."""
    a=attributes(name)
    s=text.casefold().replace('-',' ')
    def hit(p):return bool(re.search(r'\b(?:'+p+r')\b',s))
    if 'fill' in a:
        if not hit(r'(?:liquid|juice|fill|bottle|fluid|level|content)s?|overfilled|underfilled|empty'):
            return 'unresolved'
        groups=dict(high=r'over ?fill(?:ed|ing)?|too much|too (?:high|full)|higher|excess(?:ive)?|above (?:the )?(?:normal|usual|standard|expected|label|line|mark|desired)',
                    low=r'under ?fill(?:ed|ing)?|too (?:low|little)|lower|below (?:the )?(?:normal|usual|standard|expected|label|line|mark|desired)|insufficient|not enough',
                    empty=r'empty|no (?:juice|liquid|fluid|contents)')
        expected=a['fill']
    elif a.get('part') or a.get('missing')=='cable' or a.get('extra')=='cable':
        part=a.get('part','cable')
        nouns={'pushpin':r'(?:push ?)?pins?|thumbtacks?','washer':r'washers?','nut':r'nuts?',
               'long_screw':r'long(?:er)? (?:screw|bolt)s?','short_screw':r'short(?:er)? (?:screw|bolt)s?',
               'cable':r'(?:wire|cable)s?'}
        if not hit(nouns[part]):return 'unresolved'
        expected='extra' if a.get('delta',0)>0 or a.get('extra') else 'missing'
        groups=dict(extra=r'additional|extra|excess(?:ive)?|too many|more|surplus|duplicate',
                    missing=r'missing|absent|absence|fewer|too few|less|lack(?:ing)?|without|shortage')
    else:return 'unresolved'
    values=[k for k,p in groups.items() if hit(p)]
    if len(values)!=1 or hit(r'not (?:missing|absent|empty|extra|too|overfilled|underfilled)'):return 'unresolved'
    if values[0]==expected:return 'same'
    if 'low' in [expected,values[0]] and 'empty' in [expected,values[0]]:return 'unresolved'
    return 'opposite'

def audit_text(rows):
    entries=[]
    for r in rows:
        q=index()[r['ticket']]
        qs=q['questions']
        goal=q['id']+'#q004'
        q4=next((x for x in qs if x['id']==goal),None)
        val=split(q4)[2] if q4 else ''
        task=q4['task'] if q4 else 'absent'
        if q4:assert qs[3]==q4
        qd=[x['id'] for x in qs if x['task']=='Defect Description']
        entries.append(dict(id=q['id'],category=q['category'],kind=r['kind'],names=r['names'],
             name=r['name'] or ('multi' if r['names'] else 'good'),task=task,answer=val,descriptions=qd,
             polarity=direction(r['name'],val) if task=='Defect Description' else 'unresolved'))
    digest=dump('q004',entries)
    table('wording.csv',[dict(category=e['category'],name=e['name'],image=e['id'].split('/')[-1],task=e['task'],
        polarity=e['polarity'],wording=e['answer']) for e in sorted(entries,key=lambda e:(e['category'],e['name'],e['id']))])
    summary=[]
    for c,n in sorted({(e['category'],e['name']) for e in entries}):
        one=[e for e in entries if (e['category'],e['name'])==(c,n)]
        summary.append(dict(category=c,name=n,images=len(one),absent=sum(e['task']=='absent' for e in one),
              q004_describe=sum(e['task']=='Defect Description' for e in one),
              has_describe=sum(bool(e['descriptions']) for e in one),
              **{k:sum(e['polarity']==k for e in one) for k in ('same','opposite','unresolved')}))
    table('wording_by_class.csv',summary)
    return dict(digest=digest,by_kind={k:dict(Counter(e['task'] for e in entries if e['kind']==k))
                    for k in sorted({e['kind'] for e in entries})},polarity=dict(Counter(e['polarity'] for e in entries)),
                single=dict(Counter(e['task'] for e in entries if e['name'] not in ('multi','good'))))

def region(r):
    u=np.zeros((r['height'],r['width']),bool)
    for m in r['masks']:
        raw=(D/'images'/m['id']).read_bytes()
        assert sha(raw)==m['sha256'] and len(m['labels'])==1
        item=m['labels'][0]
        with Image.open(BytesIO(raw)) as im:
            assert im.mode=='L'
            h=im.histogram()
            assert sum(h[1:])==h[item['value']]==item['pixels']>0
            assert list(im.getbbox())==item['box']
            u|=np.asarray(im)>0
    assert int(u.sum())==r['area']
    labeled,n=ndimage.label(u,structure=np.ones((3,3),np.uint8))
    rect=sorted([x.start,y.start,x.stop,y.stop] for y,x in ndimage.find_objects(labeled))
    assert len(rect)==n
    return rect

def audit_images(rows,qs):
    boxes=load('mmad_bbox.json',BOX)
    seen=[]; ng=0
    for i,(r,q) in enumerate(zip(rows,qs,strict=True)):
        expired()
        assert r['ticket']==q['ticket']
        if i%250==0:print('RGB and regions',i,flush=True)
        with load_rgb(q) as im:
            assert im.mode=='RGB' and im.size==(r['width'],r['height'])
            digest=sha(f'{im.width}x{im.height}:'.encode()+im.tobytes())
        rect=region(r) if r['masks'] else []
        assert rect==sorted(boxes.get(r['id'],{}).get('gt_boxes',[])),r['id']
        ng+=len(rect)
        seen.append(dict(ticket=q['ticket'],digest=digest,n=len(rect)))
    return dict(digest=dump('decoded',seen),n=len(seen),colors=len({r['digest'] for r in seen}),
                boxes=ng,files=sum(len(r['masks']) for r in rows),multi_file_one_name=sum(
                    len(r['masks'])>1 and bool(r['name']) for r in rows),
                nout=sum(not (r['mf'] or r['mu']) for r in rows),
                nout_one=sum(not (r['mf'] or r['mu']) and bool(r['name']) for r in rows),
                outside_ref=sum(not (r['mf_ref_shared'] or r['mu_ref_shared']) for r in rows))

def main():
    ids=parents()
    freeze=ids[3]
    assert read(freeze)['inputs'][:3]==ids[:3]
    suite=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_locofields.py'))
    tests=[k for k in suite if k.startswith('test_')]
    for k in tests:suite[k]()
    assert len(tests)>=3
    rows,qs=fields(freeze),queries(freeze)
    stats=audit_text(rows)
    print(stats,flush=True)
    audit=audit_images(rows,qs)
    print(audit,flush=True)
    save('summary.json',dict(inputs=ids,tests=tests,words=stats,images=audit))
if __name__=='__main__':main()
