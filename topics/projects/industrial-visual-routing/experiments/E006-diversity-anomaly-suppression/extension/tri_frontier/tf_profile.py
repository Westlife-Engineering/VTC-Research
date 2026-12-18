"""P29c recover every point on the declared frontiers and identify observed routing duplicates."""
from argparse import ArgumentParser
import numpy as np
import tf_skyline as sky
from tf_skyline import ex,td,DS,V,M,K,KEYS,HERE,ROOT,OUT,require,hashfile,load,TOTAL
from tf_extract import select as ts
from tri_data import csv_rows,run_dir,checked_csv,REF,TOL
from common6 import sha

DEST=ROOT/'replay'
SETS=('all','drop_both','two','three','control','single_factor','full_all','four',
      'own_multiple','own_three','own_three_drop')
LEVELS=tuple((group,style)for group in SETS for style in ('alarm','joint'))
WIDTHS=(1,5,25,100)
FILES=('REPLAY.md','tf_profile.py','test_tf_profile.py','tf_skyline.py',
       '../three_actions/tri_select.py','../three_actions/tri_data.py',
       '../three_actions/tri_identify.py','../operations/control.py')


def version():
    return dict(files={k:hashfile(HERE/k)for k in FILES},
            maxima=hashfile(sky.DEST/'accepted.json'),frontiers=[list(x)for x in LEVELS],
            radii=list(WIDTHS),order=[list(x)for x in ts.ORDER],scope=td.AUTH,
            parents={name:hashfile(run_dir(name)/'accepted.json')for name in (td.TAG,td.cd.TAG)},
            inputs=hashfile(run_dir(td.TAG)/'inputs.json'),visual=hashfile(run_dir(td.cd.TAG)/'inputs.npz'),
            endpoints=list(ts.UNION),reference=list(REF))


def inc(bits,doc):
    rows=csv_rows(OUT/'maxima.csv')
    counts={(r['group'],r['comparison']):int(r['states'])for r in rows}
    require(set(doc['groups'])==set(SETS)and len(counts)==len(SETS)*4,'frontier catalog')
    for i,g in enumerate(SETS):
        ix,a=sky.result(g,doc)
        require(len(ix)==counts[g,'total'],'global order')
        for j,c in enumerate(('alarm','joint')):
            hit=ix[a[:,1+2*j]<0]
            require(len(hit)==counts[g,c]and len(hit)==len(np.unique(hit)),'all members')
            bits[hit]|=np.uint32(1<<(2*i+j))
        print('union',g,np.count_nonzero(bits),flush=True)


def spans(x):
    line=x['row']+td.COUNT*x['side'].astype(np.int32)
    q=x['state']
    hit=np.flatnonzero((np.diff(line)!=0)|(np.diff(q)!=1))+1
    left=np.r_[0,hit]
    right=np.r_[hit,len(q)]-1
    lengths=right+1-left
    return np.repeat(left,lengths),np.repeat(right,lengths)


def number(a,b):
    require(a<b and (np.isfinite(a) or np.isfinite(b)),'valid interval')
    t=float((a+b)*.5)
    if not np.isfinite(t):
        t=b if np.isneginf(a)else np.nextafter(float(a),np.inf)
    if not a<t<=b:
        t=b
    require(a<t<=b and np.isfinite(t),'finite threshold')
    return float(t)


def material(k,entry,state,left,right,bit):
    x=entry
    i=state
    side=int(x['side'][i])
    j=int(x['row'][i])
    l,u,b=td.TRIPLES[j]
    a,c=x['left'][i],x['right'][i]
    first,last=int(x['state'][left]),int(x['state'][right])
    pos=int(x['state'][i])
    total,upper=int(x['H'][i]),int(x['U'][i])
    span=min(last-pos,pos-first)
    return dict(cell=k,trial='TR%05d'%(j+1),row=j,side=td.LABEL[side],low=l,upper=u,other=b,
       H=total,U=upper,B=total-upper,state=pos,left=ts.numeric(a),right=ts.numeric(c),t=number(a,c),
       first=first,last=last,start=ts.numeric(x['left'][left]),end=ts.numeric(x['right'][right]),
       before=pos-first,after=last-pos,radius=span,**{'radius_'+str(v):int(span>=v)for v in WIDTHS},
       code=int(x['code'][i]),actions=int(x['actions'][i]),membership=int(bit),
       **{key:int(x[key][i])for key in ('control','single_factor','inside','drop_fp','drop_both',
            'over_U','over_B','over_W2','full_all','over_W2B','drop_all','drop_four')})


def catalogue(doc):
    record=ex.check()
    bits=np.zeros(TOTAL,np.uint32)
    inc(bits,doc)
    with np.load(sky.DEST/'positions.npz',allow_pickle=False)as f:
        offsets=f['bounds']
    require(len(offsets)==len(KEYS)+1 and offsets[0]==0 and offsets[-1]==TOTAL,'boundaries')
    rows=[]
    readings={k:[]for k in (*DS,V+'_min',M+'_min')}
    for j,k in enumerate(KEYS):
        a,b=offsets[j:j+2]
        q=np.flatnonzero(bits[a:b])
        if not len(q):
            continue
        x=ex.read(k,record)
        require(len(x['code'])==b-a,'length')
        first,last=spans(x)
        for i in q:
            item=material(k,x,i,first[i],last[i],bits[a+i])
            rows.append(dict(case='TF%05d'%(len(rows)+1),ordinal=int(a+i),**item))
        for d in DS:
            readings[d].append(np.column_stack((x[d+'_counts'][q],x[d+'_rank'][q])))
            if d!=K:
                readings[d+'_min'].append(x[d+'_min'][q])
    require(len(rows)==np.count_nonzero(bits) and [r['ordinal']for r in rows]==np.flatnonzero(bits).tolist(),
            'catalogue position')
    return rows,{k:np.vstack(v)for k,v in readings.items()}


def route_groups(rows,meta):
    # Compare exact per-image selection bytes, not only the compact codes.
    encoded={}
    lookup={}
    ids=np.empty(len(rows),np.int32)
    unique=[]
    stops=None
    instructions=[]
    for a in range(0,len(rows),1024):
        segment=rows[a:a+1024]
        if stops is None:
            _,stops=ts.routes(segment[:1],meta)
        sel,other=ts.routes(segment,meta)
        require(np.array_equal(other,stops),'identical input order')
        for h,r in enumerate(segment):
            idx=np.asarray(ts.roles(r)['W'],np.uint8)[sel[h]]
            signature=sha(idx.tobytes())
            i=lookup.setdefault(signature,len(lookup))
            require(i==encoded.setdefault(r['code'],len(encoded)),'duplicate correspondence')
            ids[a+h]=i
            if i==len(instructions):
                unique.append(a+h)
                instructions.append(idx)
            else:
                require(np.array_equal(idx,instructions[i]),'check hash collision')
            r['route']=i
            r['signature']=signature
    require(len(encoded)==len(lookup)==len(instructions) and len(ts.UNION)<256,'dictionary')
    return dict(mapping=ids,unique=np.asarray(unique,np.int32),stops=stops,instructions=np.stack(instructions))


def save(label,rows,verify,files,chunk=4000):
    for i in range(0,len(rows),chunk):
        loc=label+('.csv'if len(rows)<=chunk else '/part-%03d.csv'%(1+i//chunk))
        v=checked_csv(OUT/loc,rows[i:i+chunk],verify)
        require(v['bytes']<5*2**20,'table size')
        files[loc]=v


def table(label,files):
    values=[]
    for key in sorted(files):
        if key==label+'.csv'or key.startswith(label+'/part-'):
            require(hashfile(OUT/key)==files[key]['sha256'],'table '+key)
            values.extend(csv_rows(OUT/key))
    require(values,'rows '+label)
    return values


def check():
    receipt=load(DEST/'accepted.json')
    rec=receipt['design']
    require(receipt['stamp']==td.digest(rec) and rec['inputs']==version()
           and rec['paths']==hashfile(DEST/'paths.npz')
           and all(hashfile(OUT/key)==sig['sha256']for key,sig in rec['tables'].items()),'P29c manifest')
    return receipt


def run(verify):
    td.install()
    version0=version()
    doc=sky.check()
    rows,readings=catalogue(doc)
    meta=load(run_dir(td.TAG)/'inputs.json')
    bank=route_groups(rows,meta)
    loc=bank['unique'][bank['mapping']]
    for d in DS:
        require(np.array_equal(readings[d][:,:7],readings[d][loc,:7])and
          np.allclose(readings[d][:,7:],readings[d][loc,7:],rtol=0,atol=ex.DUPLICATE_TOL),
          'routing equality '+d)
    files={}
    masks=np.array([r['membership']for r in rows],np.uint32)
    summary=[]
    for j,(label,rule)in enumerate(LEVELS):
        which=(masks&(1<<j))!=0
        members=[r for r,i in zip(rows,which,strict=True)if i]
        summary.append(dict(group=label,frontier=rule,bit=j,states=len(members),
          unique_routes=len(np.unique(bank['mapping'][which])),
          **{'radius_'+str(v):sum(r['radius_'+str(v)]for r in members)for v in WIDTHS}))
    save('selections',rows,verify,files)
    save('membership',summary,verify,files)
    paths=td.p.compress(DEST/'paths.npz',dict(**bank,**readings),verify)
    design=dict(inputs=version0,paths=paths,tables=files,states=len(rows),routes=len(bank['unique']))
    require(version0==version(),'profile changed')
    td.s.rs.fixed(DEST/'accepted.json',dict(stamp=td.digest(design),design=design),verify)
    print('accepted',verify,design['states'],design['routes'],td.digest(design),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    run(parser.parse_args().verify)
