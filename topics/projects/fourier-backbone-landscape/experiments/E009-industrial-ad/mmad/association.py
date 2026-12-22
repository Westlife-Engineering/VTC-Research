"""Offline image joins and descriptive associations. No scores feed back into the model."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from seven import ALL, OUT, FULL, ROOT, CFG7, read, lines, sha, data
from stats import ARM_NAMES, jsonl

SIZE = ['<0.05%', '0.05–0.25%', '0.25–1%', '1–5%', '>=5%']
EDGES = [.0005, .0025, .01, .05]


def original():
    # Only read the matching geometry and visual diagnostics, never older test decisions.
    old = Path(read('../resolved.json')['root'])
    with open('../results/evidence_inventory.csv') as f:
        inventory = {r['path']:r['sha256'] for r in csv.DictReader(f)}
    def verified(path):
        assert sha(old/path) == inventory[path]
        return jsonl(old/path)
    samples = {r['id']:r for r in verified('samples.jsonl') if r['split']=='test'}
    for p in sorted(old.glob('*/test/[0-9].jsonl')):
        for r in verified(str(p.relative_to(old))):
            sample = samples[r['id']]
            for method in ('DivPrune','Fourier'):
                if method in r['methods']:
                    assert method not in sample
                    sample[method] = r['methods'][method]
    assert len(samples)==3887
    return {s['sha256']:s for s in samples.values()}


def spectrum(s):
    assert s['coverage'] is None and s['dct_grid']==[24,24] and s['dct_crop']==[[0,16],[0,16]]
    assert s['dct_norm']=='ortho' and 0 < s['energy_ac'] <= s['energy'] <= 1
    residual = np.array(s['residual'])
    assert residual.shape == (576,) and np.isclose(np.sqrt(np.mean(residual**2)), s['rms'],rtol=1e-5)
    return residual


def features(row, mask, selected, spectra):
    ref, query = spectra
    residual = spectrum(query)
    spectrum(ref)
    d = dict(image=row['id'], source=row['source'], product=row['category'], status=row['status'],
             ref_id=row['reference_id'], energy=query['energy'], ac=query['energy_ac'], rms=query['rms'],
             ref_ac=ref['energy_ac'], ref_rms=ref['rms'])
    assert (mask is None)==(row['status']=='normal')
    if mask is None:
        return dict(d, mask='normal')
    d.update(mask=mask['reason'] or 'spatial')
    if mask['reason']:
        return d
    gt = np.zeros(576,bool)
    gt[mask['gt_indices']]=True
    assert 0 < gt.sum() == mask['gt_count'] < 576
    for method, picks in selected.items():
        assert len(picks)==len(set(picks))==256 and min(picks)>=0 and max(picks)<576
        d[method] = gt[picks].sum()/gt.sum()
    fg, bg = residual[gt].mean(), residual[~gt].mean()
    y,x = np.where(gt.reshape(24,24))
    return dict(d, area=mask['area'], size=SIZE[np.searchsorted(EDGES,mask['area'],side='right')],
                cells=int(gt.sum()), radius=np.hypot(y.mean()-11.5,x.mean()-11.5)/12,
                residual_fg=fg, residual_bg=bg, ratio=fg/bg)


def join():
    assert sha(ROOT/'masks.jsonl')==read(ROOT/'mask-audit.json')['mask_table']
    masks = {r['id']:r for r in jsonl(ROOT/'masks.jsonl')}
    assert len(masks)==5076
    previous = original()
    full = lines(FULL/'manifest.jsonl')
    prompts = [(r,q) for r in full for q in r['questions']]
    answers = pd.DataFrame([dict(image=r['id'], task=q['task'], qid=q['id']) for r,q in prompts])
    selected, spectral = defaultdict(dict), {}
    fingerprints = {}
    for arm in ARM_NAMES:
        p=FULL/'predictions'/(arm+'.jsonl')
        assert sha(p)==read(FULL/'accepted.json')['sha256'][p.name]
        hits = []
        for (r,q),rec in zip(prompts,jsonl(p),strict=True):
            key = r['id']
            assert rec['id']==q['id'] and rec['image_id']==key and rec['arm']==arm
            hits.append(int(rec['parsed']==q['answer']))
            if arm[-1] in 'DS':
                ids=rec['selected'][-1]
                assert selected[key].setdefault(arm[-1],ids)==ids
            if arm[-1]=='F':
                assert rec['selected'][-1] is None
                for image, fp in zip([r['reference_id'],key][-len(rec['pixels']):], rec['pixels']):
                    assert fingerprints.setdefault(image,fp)==fp
                if 'spectra' in rec:
                    assert arm=='C-F' and key not in spectral
                    spectral[key]=rec['spectra']
        answers[arm]=hits
    assert len(spectral)==len(selected)==len(full)==8366
    rows, parity, alternate = [], [], []
    ref_values = {}
    for r in full:
        key = r['id']
        mask = masks.get(key)
        assert ref_values.setdefault(r['reference_id'],spectral[key][0])==spectral[key][0]
        rows.append(features(r, mask, selected[key], spectral[key]))
        if r['sha256'] in previous:
            prev = previous[r['sha256']]
            assert prev['category']==r['category'] and prev['label']==int(mask is not None)
            if mask and r['source']=='MVTec-AD':
                old_mask=dict(reason=None, gt_indices=prev['gt_indices'], gt_count=prev['gt_count'],
                              area=prev['area'])
                old_row=features(r,old_mask,selected[key],spectral[key])
                old_row['iou']=len(set(prev['gt_indices']) & set(mask['gt_indices']))/len(
                    set(prev['gt_indices']) | set(mask['gt_indices']))
                alternate.append(old_row)
            prior = prev['Fourier']
            assert prior['pixel_hash']==fingerprints[key]
            new = spectral[key][-1]
            parity.append(dict(source=r['source'], matched=1, abnormal=int(mask is not None),
                same_gt=int(mask is not None and mask.get('gt_indices')==prev['gt_indices']),
                same_D=int(selected[key]['D']==prev['DivPrune']['selected']),
                same_spectrum=int(all(prior[k]==new[k] for k in ('energy','energy_ac','rms','residual'))),
                max_rms_error=float(np.max(np.abs(np.subtract(prior['residual'],new['residual']))))))
    assert len(parity)==3832 and len(ref_values)==3554
    pd.DataFrame(parity).groupby('source').agg(dict(matched='sum',abnormal='sum',same_gt='sum',
        same_D='sum',same_spectrum='sum',max_rms_error='max')).to_csv(OUT/'earlier_parity.csv')
    frame = pd.DataFrame(rows)
    frame.to_csv(FULL/'features.csv',index=False)
    answers.to_csv(FULL/'correct.csv',index=False)
    assert len(alternate)==1226
    pd.DataFrame(alternate).to_csv(FULL/'alternate_mask.csv', index=False)
    return frame, answers


def summaries(frame, answers):
    frame.groupby(['source','mask']).size().rename('images').to_csv(OUT/'mask_inventory.csv')
    valid = frame[frame['mask']=='spatial']
    rows = []
    for group, block in [('ALL',valid),*valid.groupby('source'),*valid.groupby('size')]:
        for k in ['D','S','energy','ac','rms','ratio']:
            values=block[k]
            record=dict(group=group, metric=k, images=len(values), mean=values.mean(),
                        q25=values.quantile(.25), median=values.median(), q75=values.quantile(.75))
            if k in ('D','S'):
                record.update(full=int((values==1).sum()),omitted=int((values==0).sum()))
            rows.append(record)
    pd.DataFrame(rows).to_csv(OUT/'spatial_summary.csv',index=False)
    df = answers.merge(valid, on='image', validate='many_to_one')
    assert not df.duplicated(['image','task']).any() and set(df.task)==set(ALL[:5])
    # No pooling across tasks. These are abnormal-query accuracies, not official macros.
    rows, pairs = [], []
    for task, g in df.groupby('task'):
        for k in 'DS':
            for regime in 'ZOC':
                arm=regime+'-'+k
                for label,sub in g.groupby(np.select([g[k]==0,g[k]==1],['none','all'],default='part')):
                    rows.append(dict(task=task, arm=arm, coverage=label, n=len(sub),
                        correct=sub[arm].sum(), accuracy_pct=100*sub[arm].mean(),
                        median_area_pct=100*sub.area.median(),median_cells=sub.cells.median()))
        # Within-image comparison of selectors. Neither model sees the mask.
        for regime in 'ZOC':
            for relation, part in g.groupby(np.sign(g.D-g.S)):
                a,b = part[regime+'-D'], part[regime+'-S']
                pairs.append(dict(task=task, setting=regime, higher={-1:'S',0:'tie',1:'D'}[relation],
                    images=len(part), d_only=int((a>b).sum()), s_only=int((a<b).sum()),
                    both=int((a*b).sum()), neither=int(((1-a)*(1-b)).sum()), d_minus_s_pp=100*(a-b).mean()))
    pd.DataFrame(rows).to_csv(OUT/'coverage_accuracy.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'selector_pairs.csv',index=False)
    return df


def slope(group, predictor, outcome, adjusted, spatial=True):
    """OLS via within-stratum demeaning and partial regression. HC1 at image level."""
    keys = ['source','product'] + (['size'] if spatial else [])
    n=len(group)
    x = np.asarray(predictor,dtype=float)*10
    y = np.asarray(outcome,dtype=float)*100
    regressors=[x,y]
    if spatial and adjusted:
        regressors.extend([np.log(group.area),np.log(group.cells),group.radius])
    design=pd.DataFrame(np.column_stack(regressors),index=group.index)
    if adjusted:
        groups = design.groupby([group[key] for key in keys])
        centered=(design-groups.transform('mean')).to_numpy()
        rank = groups.ngroups
    else:
        centered=(design-design.mean()).to_numpy()
        rank=1
    z=centered[:,2:]
    resid=centered[:,:2]
    if z.shape[1]:
        beta,_,dim,_=np.linalg.lstsq(z,resid,rcond=None)
        resid=resid-z@beta
        rank+=dim
    u,v=resid.T
    assert u@u>1e-8 and n>rank+1
    b=u@v/(u@u)
    error=v-u*b
    se=np.sqrt(np.sum((u*error)**2)*n/(n-rank-1))/(u@u)
    return dict(images=n, controls='within' if adjusted else 'none', rank=rank+1,
                slope_pp_per_0_1=b,hc1_low=b-1.96*se,hc1_high=b+1.96*se)


def associations(frame, answers, spatial):
    rows=[]
    def add(group,task,xname,x,yname,y,mask):
        for adjust in (False,True):
            rows.append(dict(task=task, subset='spatial' if mask else 'all', predictor=xname,
                             outcome=yname, **slope(group,x,y,adjust,mask)))
    for task,g in spatial.groupby('task'):
        for regime in 'ZOC':
            d,s,f = [regime+'-'+m for m in 'DSF']
            for arm in (d,s):
                add(g,task,arm[-1],g[arm[-1]],arm,g[arm],True)
            add(g,task,'D-S',g.D-g.S,d+' minus '+s,g[d]-g[s],True)
            for k in ('ratio','ac'):
                add(g,task,k,g[k],f,g[f],True)
                if regime!='C':
                    add(g,task,k,g[k],f+' minus '+regime+'-V',g[f]-g[regime+'-V'],True)
        for k in ('ratio','ac'):
            add(g,task,k,g[k],'C-F minus O-F',g['C-F']-g['O-F'],True)
    # Multiple object questions on a query share one predictor. Give each query one vote.
    means=answers.groupby(['image','task'])[['Z-F','O-F','C-F']].mean().reset_index()
    for task,g in means.merge(frame,on='image',validate='many_to_one').groupby('task'):
        # Path status is fixed except on Anomaly Detection.
        g=g.assign(product=g['product']+'_'+g['status'])
        for k in ('ac','ref_ac'):
            for a,b in [('O-F','Z-F'),('C-F','O-F'),('C-F','Z-F')]:
                add(g,task,k,g[k],a+' minus '+b,g[a]-g[b],False)
    pd.DataFrame(rows).to_csv(OUT/'associations.csv',index=False)


def sensitivity(frame, answers):
    old=pd.read_csv(FULL/'alternate_mask.csv')
    new=frame[(frame.source=='MVTec-AD')&(frame['mask']=='spatial')]
    assert set(old.image)==set(new.image) and len(old)==len(new)==1226
    info=[]
    outputs=[]
    for version,sample in [('MMAD',new),('original',old)]:
        for cat,g in [('ALL',sample),*sample.groupby('product')]:
            iou=old.iou[old.image.isin(g.image)]
            info.append(dict(version=version,product=cat,n=len(g),same_cells=int((iou==1).sum()),
                disjoint=int((iou==0).sum()),mean_iou=iou.mean(),median_cells=g.cells.median(),
                mean_D=g.D.mean(), mean_S=g.S.mean(),mean_ratio=g.ratio.mean()))
        for task,g in answers.merge(sample,on='image',validate='many_to_one').groupby('task'):
            for regime in 'ZOC':
                for k in ('D','S','ratio'):
                    arm=regime+'-'+('F' if k=='ratio' else k)
                    outputs.append(dict(version=version,task=task,arm=arm,predictor=k,
                                        **slope(g,g[k],g[arm],True)))
    pd.DataFrame(info).to_csv(OUT/'mask_versions.csv', index=False)
    pd.DataFrame(outputs).to_csv(OUT/'mask_sensitivity.csv', index=False)


if __name__=='__main__':
    frame, answers = join()
    spatial = summaries(frame, answers)
    associations(frame, answers, spatial)
    sensitivity(frame, answers)
