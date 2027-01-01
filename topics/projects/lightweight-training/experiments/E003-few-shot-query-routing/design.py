"""Prespecified quality arms and paired questions named by the E003 plan."""
from pathlib import Path
import engine as e
import matrix as m
from matrix import fitted, arm, BUDGETS


def native():
    t0=dict(native=True)
    arms=[arm(256,'T0_full',t0,'full','')]
    for k in BUDGETS:
        arms.extend(arm(k,'T0_wide_'+w.lower(),t0,'wide',w) for w in ('A','AB'))
    return arms


def shared(fits,r3_path,seed=42):
    arms=m.primary(fits,r3_path,seed,include_native=False)
    model=fitted(fits,f't1-s{seed}')
    for k in BUDGETS:
        arms.extend(arm(k,'r2_p1_'+pos,model,'r2',position=pos) for pos in ('shift','scale','shift26','text_shift','global_shift','scale_shuffle'))
    return arms


def bridge(fits,r3_path,seed=42):
    arms=[arm(k,'wide_a',fitted(fits,f't1-s{seed}'),'wide','A') for k in BUDGETS]
    return dict(label='B1, B3 and historical B4 Wide(A) replay',
        hypothesis='Numerical effects of prompt batching and changes in matched neighbors before mask analysis.',
        files=e.file_names('dev1'),jobs=[dict(module='extensions',action='replay',split='dev1',
        support_seed=42,arms=arms,r3=e.read(r3_path)['heads']['r2']['final'])])


def relation_sensitivity(fits, seed=42):
    model=fitted(fits,f't1-s{seed}')
    return [arm(k,mode+'_'+name,model,mode,weight=weight)
            for k in BUDGETS for name,weight in [('lo',.125),('hi',.5)]
            for mode in ('r2','r2_shuffle')]


def trained(fits, kind, seed=42, *, transfer=True):
    result=[]
    for name,f in sorted(fits.items()):
        s=f['spec']
        if s['type']!=kind or s['seed']!=seed:
            continue
        model=fitted(fits,name)
        k=s['k']
        short=name.removeprefix(f'{kind}-k{k}-').removesuffix(f'-s{seed}')
        main=arm(k,f'{kind}_{short}',model,s['mode'],s['which'],position=s.get('position','p0'))
        if 'router_head' in s:
            main.update(router_head=s['router_head'])
        result.append(main)
        if transfer and kind=='t4':
            options={'wide_a':[('wide','AB')], 'wide_ab':[('wide','A'),('r2','AB')],
                     'r2_ab':[('wide','AB')]}
            for mode,which in options.get(short,[]):
                result.append(dict(main,name=main['name']+f'_on_{mode}_{which.lower()}',mode=mode,which=which))
    return result


def transferred(fits,seed=42,*,ablate=True):
    result=[]
    for a in trained(fits,'t2',seed):
        k=a['k']
        label=a['name'].split('.t2_',1)[1]
        for mode in ('wide','r2'):
            key=f'k{k}.t2_{mode}_{label}'
            result.append(dict(a,name=key,mode=mode))
            if not ablate:
                continue
            controls={}
            if label=='p2_coords':
                controls={x:dict(output_mode=x) for x in ('zero','shuffled','mean','random')}
                controls['half']=dict(strength=.5)
            if label=='p3_coords_dynamic':
                controls={'permuted':dict(shuffle_conditions=True),'half':dict(strength=.5),
                          'random':dict(output_mode='random'),'mean':dict(output_mode='mean')}
            for variant,params in controls.items():
                result.append(dict(a,name=key+'_'+variant,mode=mode,controls=params))
    return result


def main_design(available):
    """Use only present arms. The returned enumerated design is persisted with all scores."""
    available=set(available)
    pairs,controls,coverage,groups=[],[],[],{}
    def pair(a,b,*,diagnose=False,numeric=False):
        left,right=prefix+a,prefix+b
        if left in available and right in available:
            if (left,right) not in pairs:
                pairs.append((left,right))
            if diagnose:
                coverage.append((left,right))
            if numeric:
                controls.append((left,right))
    def cross(label,a,b,c,d):
        names=[prefix+x for x in (a,b,c,d)]
        if set(names)<=available:
            groups[prefix+label]=names
            for x,y in ((a,b),(c,d),(a,c),(b,d)):
                pair(x,y)
    for k in BUDGETS:
        prefix=f'k{k}.'
        for mode in ('wide','r2','global'):
            pair(mode+'_a',mode+'_b')
            pair(mode+'_a',mode+'_ab',diagnose=True)
            pair(mode+'_b',mode+'_ab',diagnose=True)
            pair(mode+'_ab',mode+'_abcd',diagnose=True)
            pair(mode+'_a',mode+'_abcd')
        for ref in ('wide_a','wide_ab'):
            pair(ref,'global_abcd',diagnose=True)
        pair('wide_a','global_ab')
        pair('global_ab','r2_ab')
        if k==16:
            for suffix in ('fixed_letter','cross_letter'):
                pair('t3_wide_p0','t3_loc_'+suffix)
            pair('t3_loc_fixed_letter','t3_loc_cross_letter')
        cross('global_support_gain','wide_a','wide_ab','global_a','global_ab')
        cross('global_support_gain_4','wide_ab','wide_abcd','global_ab','global_abcd')
        for end in ('a','b','ab','abcd'):
            pair('global_'+end,'wide_'+end)
            pair('wide_'+end,'r2_'+end,diagnose=True)
        cross('support_gain','wide_a','wide_ab','r2_a','r2_ab')
        cross('support_gain_4','wide_ab','wide_abcd','r2_ab','r2_abcd')
        for base in ('pool','div'):
            pair(base,'wide_a')
            pair(base,'wide_ab')
        for mode in ('mixed','average','r2_periphery_weight','r2_periphery_joint','r2_shuffle','r3_wide'):
            pair('wide_ab',mode,diagnose=mode in ('average','mixed','r2_shuffle'))
        for other in ('r2_mean','r2_shuffle','r2_periphery_joint','r2_periphery_weight','r3_r2','r3_r2_center'):
            pair('r2_ab',other,diagnose=other in ('r2_shuffle','r3_r2'))
        for base in ('r2_mean','r3_r2_center','r3_wide'):
            pair(base,'r3_r2',diagnose=True)
        pair('average','r3_wide')
        for mode,mean in [('wide','average'),('r2','r2_mean')]:
            free='r4_'+mode
            for comp in [mode+'_ab',mean,'r3_'+mode,free+'_project']:
                pair(comp,free,diagnose=True)
            pair(mode+'_ab',free+'_project')
        pair('r4_wide','r4_r2')
        for suffix in ('lo','hi'):
            alt='r2_'+suffix
            shuffle='r2_shuffle_'+suffix
            pair('wide_ab',alt,diagnose=True)
            pair('wide_ab',shuffle)
            pair('r2_ab',alt,diagnose=True)
            pair(alt,shuffle,diagnose=True)
            cross('weight_'+suffix,'r2_shuffle','r2_ab',shuffle,alt)
        for tag in ('wide_a','wide_ab'):
            pair('T0_'+tag,tag)
            pair('T0_'+tag,'t4_'+tag)
        pair('T0_wide_a','T0_wide_ab')
        for pos in ('shift','shift26','text_shift','global_shift','scale','scale_shuffle'):
            pair('wide_ab','p1_'+pos,numeric=True)
            cross('P1_'+pos,'wide_ab','p1_'+pos,'r2_ab','r2_p1_'+pos)
        pair('p1_shift','p1_text_shift')
        pair('p1_scale_shuffle','p1_scale')
        for h in ('p2_coords','p3_coords_dynamic','p4_coords_dynamic'):
            cross('transfer_'+h,'wide_ab','t2_wide_'+h,'r2_ab','t2_r2_'+h)
        for m0 in ('wide','r2'):
            base=m0+'_ab'
            for target in sorted(available):
                if target.startswith(prefix+'t2_'+m0+'_'):
                    tag=target[len(prefix):]
                    pair(base,tag,numeric=True)
            for h,modes in (('p2_coords',('p2_shuffled','p2_constant','p2_coords_shuffled',
                      'p2_coords_zero','p2_coords_mean','p2_coords_half','p2_coords_random')),
                    ('p3_coords_dynamic',('p3_coords','p3_shuffled_dynamic','p3_coords_dynamic_half',
                      'p3_coords_dynamic_permuted','p3_coords_dynamic_mean','p3_coords_dynamic_random','p2_coords')),
                    ('p4_coords_dynamic',('p4_coords','p4_global','p2_coords','p3_coords_dynamic'))):
                for c in modes:
                    pair('t2_'+m0+'_'+c,'t2_'+m0+'_'+h)
            b='t3_'+m0+'_'
            pair(base,b+'p0')
            for h in ('p2','p2_constant','p2_shuffled','shift','scale','p3','p4','shift26','text_shift','global_shift','scale_shuffle'):
                pair(b+'p0',b+h)
            for c in ('constant','shuffled'):
                pair(b+'p2_'+c,b+'p2')
            for rule in ('shift','scale','shift26'):
                pair(b+'p2',b+rule)
            pair(b+'shift',b+'text_shift')
            pair(b+'scale_shuffle',b+'scale')
            for head,controls0 in (('p3',('coords','shuffled_dynamic')),('p4',('coords','global'))):
                for inp in controls0:
                    pair(b+head+'_'+inp,b+head)
                pair('t2_'+m0+'_'+head+'_coords_dynamic',b+head)
                pair(b+'p2',b+head)
            pair('t2_'+m0+'_p2_coords',b+'p2')
            pair(b+'p0','t4_'+base)
            for aux in ('full_type','specific_type','pool_all','pool_random','pool_positive'):
                pair(b+'p0',b+aux)
            pair(b+'full_type',b+'specific_type')
            pair(b+'pool_all',b+'pool_positive')
            pair(b+'pool_random',b+'pool_positive')
            pair(b+'specific_type',b+'pool_positive')
            for tag,anchor in [('t2_'+m0+'_',base),(b,b+'p0')]:
                for source in ('peak','shuffled','count','constant'):
                    pair(anchor,tag+'p5_'+source)
                for control in ('shuffled','count','constant','peak_zero','peak_random','peak_opposite'):
                    pair(tag+'p5_'+control,tag+'p5_peak')
                marked=tag+'p5_peak'
                for intervention in ('centered','centered_opposite','common'):
                    pair(anchor,marked+'_'+intervention)
                pair(marked+'_centered_opposite',marked+'_centered')
                pair(marked+'_centered',marked)
                pair(marked+'_common',marked)
                cross(marked+'_parts',marked+'_zero',marked+'_centered',marked+'_common',marked)
                pair(tag+('p2_coords' if anchor==base else 'p2'),tag+'p5_peak')
            pair('t2_'+m0+'_p5_peak',b+'p5_peak')
        cross('transfer_p5','wide_ab','t2_wide_p5_peak','r2_ab','t2_r2_p5_peak')
        cross('transfer_p5_centered','wide_ab','t2_wide_p5_peak_centered','r2_ab','t2_r2_p5_peak_centered')
        for h in ('p2','shift','scale','p3','p4','shift26','text_shift','global_shift','scale_shuffle','p5_peak'):
            cross('matched_'+h,'t3_wide_p0','t3_wide_'+h,'t3_r2_p0','t3_r2_'+h)
        for tag in ('r2','r2_center','wide'):
            pair('r3_'+tag,'t3_r3_'+tag)
            pair('t3_'+('wide' if tag=='wide' else 'r2')+'_p0','t3_r3_'+tag)
        pair('t3_r3_r2_center','t3_r3_r2')
        pair('t3_r3_wide','t3_r3_r2')
        for mode in ('wide_a','wide_ab','r2_ab'):
            pair(mode,'t4_'+mode)
        if k==16:
            for anchor in ('t4_wide_ab','t4c_wide_ab','t3_wide_p0','wide_ab'):
                pair(anchor,'early_vis_wide_ab')
        pair('t4_wide_a','t4_wide_ab')
        pair('t4_wide_ab','t4_r2_ab')
        pair('t4_wide_ab','t4_wide_ab_on_r2_ab',diagnose=True)
        cross('deployment_specific','wide_ab','r2_ab','t4_wide_ab','t4_r2_ab')
        cross('retrain_2shots','t4_wide_a','t4_wide_a_on_wide_ab','t4_wide_ab_on_wide_a','t4_wide_ab')
        cross('retrain_router','t4_wide_ab','t4_wide_ab_on_r2_ab','t4_r2_ab_on_wide_ab','t4_r2_ab')
        cross('one_or_two','wide_a','wide_ab','t4_wide_a','t4_wide_ab')
        pair('wide_a','ct_full_wide_a')
        pair('wide_a','ct_single_a')
        pair('ct_full_wide_a','ct_single_a')
        pair('ct_full_wide_ab','ct_single_ab')
        pair('t4_wide_a','ct_single_a')
        pair('ct_single_a','t3_wide_p0')
        pair('ct_single_a','t3_r2_p0')
        pair('ct_single_a','ct_wide_on_a')
        pair('ct_wide_on_a','t3_wide_p0')
        pair('ct_single_ab','t3_wide_p0')
        cross('continued_support','ct_single_a','ct_single_ab','ct_wide_on_a','t3_wide_p0')
        if k==16:
            cross('continued_support_a_b','ct_single_a','ct_single_ab','ct_b_on_a','ct_b_on_ab')
            cross('continued_support_b_ab','ct_b_on_a','ct_b_on_ab','ct_wide_on_a','t3_wide_p0')
        cross('continued_router','t3_wide_p0','ct_wide_on_r2','ct_r2_on_wide','t3_r2_p0')
        source='16' if k==64 else '64'
        w,r='ct_wide_from_'+source,'ct_r2_from_'+source
        pair(w,r)
        cross('transferred_router',w,w+'_on_r2',r+'_on_wide',r)
        cross('budget_by_train_route_wide',w,r+'_on_wide','t3_wide_p0','ct_r2_on_wide')
        cross('budget_by_train_route_r2',w+'_on_r2',r,'ct_wide_on_r2','t3_r2_p0')
        cross('continued_vs_full','ct_full_wide_ab','t3_wide_p0','ct_full_r2_ab','t3_r2_p0')
        for mode in ('wide','r2'):
            full='ct_full_'+mode+'_ab'
            matched='t3_'+mode+'_p0'
            transfer='ct_'+mode+'_from_'+str(64 if k==16 else 16)
            pair(mode+'_ab',full)
            pair(full,matched)
            pair(full,transfer)
            pair(transfer,matched)
            repeat='t4c_'+mode+'_ab'
            pair('t4_'+mode+'_ab',repeat)
            pair(matched,repeat)
            pair(full,repeat)
            cross('continued_'+mode+'_pretrain',mode+'_ab',matched,'t4_'+mode+'_ab',repeat)
        if 'k256.full' in available:
            for tag in ('wide_a','wide_ab','r2_ab','pool','div'):
                if prefix+tag in available:
                    pairs.append(('k256.full',prefix+tag))
    prefix='k256.'
    pair('T0_full','full')
    pair('full','ct_full')
    return dict(pairs=pairs,controls=controls,coverage=coverage,groups=groups)


def timing_arms(fits):
    full=fitted(fits,'t1-s42')
    arms=[arm(256,'full',full,'full','')]
    for k in BUDGETS:
        arms.extend([arm(k,'wide_a',full,'wide','A'),arm(k,'wide_ab',full),arm(k,'r2_ab',full,'r2')])
    return arms


def timing_spec(arms,policy='resident',stages=False):
    e.check(policy in ('resident','upload','cold') and (not stages or policy=='resident'), 'timing condition')
    repeats=3 if policy=='resident' and not stages else 1
    four=any(a['which']=='ABCD' for a in arms)
    files=set(e.file_names('dev1',four=four)+e.file_names('train64'))
    if four:
        files.add('train64-4shot-warmup.jsonl')
    return dict(label=f'RGB to first token, {policy}, '+('separate stage profile' if stages else 'end to end'),
                hypothesis='Measure the incremental cost of matched supports, routing and position under the same backend.',
                files=sorted(files),
                jobs=[dict(module='timing',split='dev1',support_seed=42,reorder=False,policy=policy,stages=stages,arms=arms,
                    warmup_per_arm=16,repeats=repeats,panel=192,batch=1,
                    boundary='already decoded RGB to greedy full-vocabulary ID on host, no later tokens')])
