"""Portable reconstruction checks using built-in Python only. No raw data or environment."""
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import mean,median

HERE=Path(__file__).resolve().parents[1]
REPO=HERE.parents[4]
OUT=HERE/'results/value'
CORE=('Q01','Q06','Q11','Q19','Harmonic')


def near(a,b):
    assert abs(float(a)-float(b))<1e-9,(a,b)


def verify(p,h):
    assert p.resolve().is_relative_to(REPO) and sha256(p.read_bytes()).hexdigest()==h,p


def rows(folder,key):
    path=folder/(key+'.csv')
    assert path.is_file()!=Path(str(path)+'.gz').is_file(),path
    with (path.open('rt',encoding='utf8') if path.is_file() else gzip.open(str(path)+'.gz','rt',encoding='utf8')) as f:
        reader=csv.DictReader(f)
        assert not set(reader.fieldnames).intersection({'uid','file','path','key','group','image_id','mask'})
        assert len(reader.fieldnames)==len(set(reader.fieldnames))
        data=list(reader)
        assert all(None not in r and None not in r.values() for r in data)
        return data


def index(rows,fields):
    out={}
    for r in rows:
        k=tuple(r[s] for s in fields.split())
        assert k not in out,k
        out[k]=r
    return out


def families(t):
    axis='study arm method'
    atlas=index(t['atlas'],axis)
    c=defaultdict(list)
    for r in t['atlas_class']:
        c[r['study'],r['arm'],r['method']].append(r)
    assert set(c)==set(atlas) and len({k[0] for k in c})==15
    assert len([k for k in c if k[0]=='P2b'])==128
    for name,n in [('P2b_controls',200),('P2b_ref2',32),('P2b_ref3',32),('P2b_M',24)]:
        aux=[r for k,r in atlas.items() if k[0]==name]
        assert len(aux)==n
        if name=='P2b_M':
            assert all(r['arm']!='M' and r['reference_arm']=='M' for r in aux)
        assert sum(int(r['timing_rows']) for r in aux)==(92 if name=='P2b_controls' else 0)
    rates=defaultdict(int)
    for r in t['atlas_timing']:
        rates[r['study'],r['arm'],r['method']]+=1
    for k,r in atlas.items():
        assert r['area_pct']=='10' and r['hotspot_pct']=='1'
        assert int(r['timing_rows'])==rates[k]
        assert len(c[k])==7
        for metric in ('coverage','miss'):
            a,b=[[float(v[metric]) for v in c[k] if v['db']==name] for name in ('a2','real')]
            assert len(a)==4 and len(b)==3
            near(r[metric],(mean(a)+mean(b))/2)
            near(r['a2_'+metric],mean(a))
            near(r['real_'+metric],mean(b))
            a2=[float(v[metric]) for v in c[k] if v['db']=='a2' and v['category']!='vial']
            near(r['without_vial_'+metric],(mean(a2)+mean(b))/2)
    for r in t['atlas_controls']:
        x=atlas[r['study'],r['arm'],r['method']]
        y=atlas[r['study'],r['arm'],r['control']]
        near(r['delta'],float(x['coverage'])-float(y['coverage']))
    assert len(t['geometry'])==6
    return atlas


def models(t,atlas):
    key='stage arm method'
    pooled=index(t['model'],key)
    missed=index(t['missed'],key)
    individual=index(t['missed_classes'],key+' db category')
    cells=index(t['model_classes'],key+' db category')
    assert cells.keys()==individual.keys() and pooled.keys()==missed.keys()
    assert len(pooled)==148 and len(individual)==7*len(pooled)==len(t['model_classes'])
    assert len(t['vision'])==8
    for k,r in pooled.items():
        if k[0]=='P2b':
            near(r['signal_coverage'],atlas[k]['coverage'])
        else:
            near(float(r['signal_only'])+float(r['both']),r['signal_coverage'])
            near(float(r['model_only'])+float(r['both']),r['model_coverage'])
        assert sum(int(r['regions_'+v]) for v in ['signal_only','model_only','both','neither'])==int(r['regions'])
        assert int(r['exclusive_regions_low'])<=int(r['exclusive_regions_high'])<=int(r['regions_signal_only'])
        assert int(r['extra_false_opens'])+int(r['joint_false_opens'])==int(r['signal_false_opens'])
        assert int(r['extra_false_groups'])+int(r['joint_false_groups'])==int(r['signal_false_groups'])
        assert 0<=int(r['model_exclusive_low'])<=int(r['model_exclusive_high'])<=int(r['regions_model_only'])
        assert 0<=int(r['uncovered_low'])<=int(r['uncovered_high'])<=int(r['regions_neither'])
        assert int(r['extra_tiny_low'])<=int(r['extra_tiny_high'])<=int(r['model_tiny_missed'])
        m=missed[k]
        assert r['contact_on_model_misses']==m['contact_images'] and r['model_tiny_missed']==m['model_missed_images']
        assert not r['half_images_on_model_misses']
        rows=[v for q,v in individual.items() if q[:3]==k]
        assert len(rows)==7 and sum(int(z['model_missed_images']) for z in rows)==int(m['model_missed_images'])
        assert all((int(v['groups'])>=5)==bool(v['ungated_half_coverage']) for v in rows)
        block=[cells[k+(v['db'],v['category'])] for v in rows]
        for field in ('regions_signal_only','regions_model_only','regions_both','regions_neither',
                      'exclusive_regions_low','exclusive_regions_high','model_exclusive_low','model_exclusive_high',
                      'extra_false_opens','extra_false_groups','extra_tiny_low','extra_tiny_high',
                      'normal_images','normal_groups','uncovered_low','uncovered_high'):
            assert sum(int(v[field]) for v in block)==int(r[field])
        for v in block:
            n,s,a=(int(v[f]) for f in ('tiny_images','signal_tiny_open','model_tiny_detected'))
            assert int(v['extra_tiny_low'])==max(0,s-a) and int(v['extra_tiny_high'])==min(s,n-a)
            assert int(v['same_image_shared_groups'])<=min(int(v['joint_false_groups']),int(v['joint_false_opens']))
        good=[v for v in rows if v['ungated_half_coverage']]
        assert len(good)==int(m['eligible_classes'])
        for field,source in [('eligible_images','model_missed_images'),('eligible_groups','groups'),
                             ('eligible_contact_images','contact_images')]:
            assert int(m[field])==sum(int(v[source]) for v in good)
        for db in ('real','a2'):
            rates=[float(v['ungated_half_coverage']) for v in good if v['db']==db]
            assert len(rates)==int(m[db+'_classes'])
            if rates:
                near(mean(rates),m[db+'_half'])
            else:
                assert not m[db+'_half']
        assert bool(m['equal_half'])==bool(m['real_half'] and m['a2_half'])
        if m['equal_half']:
            near(m['equal_half'],(float(m['a2_half'])+float(m['real_half']))/2)


def fusions(t,atlas):
    pairs=index(t['fusion_changes'],'arm method parent')
    assert len(t['fusion'])==32 and len(pairs)==64 and len(t['fusion_interactions'])==32
    for f in t['fusion']:
        a,b=f['arm'],f['method']
        near(f['coverage'],atlas['frequency',a,b]['coverage'])
        assert sum(int(f[k+'_regions']) for k in ('neither','a_only','b_only','both'))==784
        for parent in (f['source_a'],f['source_b']):
            r=pairs[a,b,parent]
            assert sum(int(r[k]) for k in ('both_hit','parent_only_hit','fusion_only_hit','both_below_half'))==784
            assert int(r['net_regions'])==int(r['fusion_only_hit'])-int(r['parent_only_hit'])
            assert int(r['parent_only_hit'])==int(r['exclusive_lost'])+int(r['shared_parent_lost'])
            assert int(r['fusion_only_hit'])==int(r['other_exclusive_gained'])+int(r['neither_parent_gained'])
            assert int(r['parent_exclusive'])==int(r['exclusive_lost'])+int(r['exclusive_kept'])
            near(r['delta'],float(f['coverage'])-float(atlas['frequency',a,parent]['coverage']))
            if parent==f['strong_parent']:
                near(f['delta_vs_strong'],r['delta'])
                near(f['delta_vs_strong'],float(f['coverage'])-max(float(f['coverage_a']),float(f['coverage_b'])))
    for r in t['fusion_interactions']:
        near(r['delta'],float(r['candidate_mean'])-float(r['opponent_mean']))


def development(t):
    other=HERE/'results/transfer'
    means={r['method']:r for r in rows(other,'means') if r['fold']=='A' and r['arm']=='M'}
    high={r['method']:r for r in rows(other,'high') if r['fold']=='A' and r['arm']=='M'}
    bounds={r['pool']:r for r in t['headroom']}
    assert len(bounds)==12 and len(t['exclusive'])==21
    only=index(t['exclusive'],'pool method')
    for (p,m),r in only.items():
        assert r['regions']=='544' and p in ('core','all16')
        for name in ['coverage','miss']:
            near(r[name],means[m][name])
        for name in ['covered','high','high_covered']:
            assert r[name]==high[m][name]
        assert r['high_untouched']==high[m]['high_missed']
        near(r['high_repaired'],float(r['coverage'])+float(r['high_without_half_macro']))
        if p=='core':
            assert int(r['unique'])>=int(only['all16',m]['unique'])
    for s,r in bounds.items():
        assert (int(r['regions']),int(r['images']),int(r['products']))==(544,503,12)
        a,b,c,d=(float(r[k]) for k in ('fixed','by_product','by_image','union'))
        assert 0<=a<=b+1e-12 and b<=c+1e-12 and c<=d+1e-12 and d<=1
        assert int(r['all_zero_contact'])<=int(r['all_uncovered'])
    pairs=index(t['alternatives'],'method control')
    assert set(pairs)==set(combinations(CORE,2))
    for (a,b),r in pairs.items():
        area=bounds[a+'+'+b]
        assert int(r['neither'])==int(area['all_uncovered'])
        assert sum(int(r[k]) for k in ['left','right','both','neither'])==544
        assert sum(int(r[k]) for k in ['gained','lost','tied'])==503
        near(r['delta'],float(means[a]['coverage'])-float(means[b]['coverage']))
        for label,x,y in [('union','left_macro','right_macro'),('by_image','image_left_only','image_right_only')]:
            near(area[label],float(means[b]['coverage'])+float(r[x]))
            near(area[label],float(means[a]['coverage'])+float(r[y]))
    strata=index([v for v in rows(other,'strata') if v['fold']=='A'],'attribute level method')
    for r in t['structure']:
        if r['attribute']=='all':
            near(r['shared_gap'],1-float(bounds['+'.join(CORE)]['union']))
        elif r['attribute']!='category':
            for m in CORE:
                ref=strata[r['attribute'],r['level'],m]
                assert ref['regions']==r['regions'] and ref['images']==r['images']
                near(ref['coverage'],r[m])
                near(ref['region_miss'],r[m+'_no_contact'])


def rank_corr(data,a,b,cue):
    """Compute twice-centered mid-ranks by direct pair counts, including ties."""
    def centered(seq):
        return [sum((x>y)-(x<y) for y in seq) for x in seq]
    x=centered([float(r[cue]) for r in data])
    y=centered([float(r[a])-(float(r[b]) if b else 0.) for r in data])
    den=sum(v*v for v in x)*sum(v*v for v in y)
    return sum(v*w for v,w in zip(x,y))/den**.5 if den else None


def reliability(t):
    panels=defaultdict(list)
    for r in t['concordance_class']:
        panels[r['target'],r['method'],r['control']].append(r)
        assert sum(int(r[k]) for k in ('left','right','tied'))==int(r['images'])
    assert len(panels)==20 and len(t['concordance'])==280
    for r in t['concordance']:
        classes=panels[r['target'],r['method'],r['control']]
        assert len(classes)==12 and sum(int(c['images']) for c in classes)==503
        used=[c for c in classes if min(int(c['left']),int(c['right']))>=int(r['min_each'])]
        assert len(used)==int(r['products'])==sum(int(r[k]) for k in ('above','equal','below'))
        for col in ('left','right','tied'):
            assert int(r[col])==sum(int(v[col]) for v in used)
        assert int(r['calibration_normals'])==(32 if r['cue']=='cal_rank' else 0)
        values=[float(c[r['cue']]) for c in used]
        if values:
            assert min(values)>=0 and max(values)<=1
            near(mean(values),r['average'])
            near(median(values),r['median'])
        else:
            assert not r['average'] and not r['median']
        if len(values)>=2:
            loo=[mean(values[:i]+values[i+1:]) for i in range(len(values))]
            near(min(loo),r['omit_low'])
            near(max(loo),r['omit_high'])
    cal=t['calibration_products']
    trend=index(t['calibration_trends'],'method control cue')
    profile=index([r for r in t['structure'] if r['attribute']=='category'],'level')
    assert len(index(cal,'category'))==len(profile)==12 and len(trend)==45
    for r in cal:
        assert int(r['normal_calibration'])==32
        ref=profile[r['category'],]
        assert int(r['tiny_groups'])==int(ref['images'])
        for m in CORE:
            near(r[m],ref[m])
    for (a,b,cue),r in trend.items():
        assert int(r['products'])==12 and int(r['calibration_normals'])==32
        actual=rank_corr(cal,a,b,cue)
        assert bool(r['rho'])==(actual is not None)
        if actual is not None:
            near(actual,r['rho'])
        loo=[rank_corr(cal[:i]+cal[i+1:],a,b,cue) for i in range(len(cal))]
        valid=[v for v in loo if v is not None]
        assert int(r['omissions'])==len(valid)
        if valid:
            near(min(valid),r['omit_low'])
            near(max(valid),r['omit_high'])
        else:
            assert not r['omit_low'] and not r['omit_high']


def validate(folder=OUT):
    assert __debug__
    meta=json.loads((folder/'evidence.json').read_bytes())
    assert meta['gpu_hours']==0 and len(set(meta['parents']))==len(meta['parents'])==17
    for section in ['versions','sources']:
        for path,h in meta[section].items():
            verify(REPO/path,h)
    transfer=HERE/'results/transfer/evidence.json'
    registered=json.loads((HERE/'results/runs'/(meta['parents'][-1]+'.json')).read_bytes())
    assert registered['run_id']==json.loads(transfer.read_bytes())['run']
    assert registered['status']=='passed' and registered['study']=='transfer'
    verify(transfer,registered['acceptance']['evidence_sha256'])
    fields={k:v for k,v in meta.items() if k not in ('run','protocol','published','rows')}
    assert sha256(json.dumps(fields,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==meta['protocol']
    for p,h in meta['published'].items():
        assert sha256((folder/p).read_bytes()).hexdigest()==h
    t={k:rows(folder,k) for k in meta['rows']}
    assert {k:len(v) for k,v in t.items()}==meta['rows']
    a=families(t)
    models(t,a)
    fusions(t,a)
    development(t)
    reliability(t)
    return meta,t


if __name__=='__main__':
    meta,t=validate()
    print('verified',meta['run'],len(t['atlas']),'historical rows,',len(t['model']),'signal/model pairs,',
          len(t['fusion']),'same-budget fusions,',len(t['concordance']),'conditional diagnostics.')
