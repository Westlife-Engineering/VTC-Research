"""Full comparison of the top-tier interventions, including zero-change controls."""
from collections import defaultdict
import argparse
from common6 import DS,require
from analysis6 import keyed
import tier_assess as report
from tier_assess import p,study,cb
import additional_tables as emit

HISTORY=(*emit.PAST,'transmission','equal_support','risk_proxy','consensus','split_width')
K=('micro_tp','fp','tp','micro_tp_at_05','auroc','ap')
COUNTS=('top_n','top_pos','top_micro','drop','drop_pos','drop_micro','level_change',
        'endpoint_change','gain','loss','gained_below','lost_below','removed_fp','new_fp')


def build(tabs,q,stamp):
    ids=keyed(tabs['assignments'],'arm')
    screen=keyed(tabs['screens'],'dataset','arm')
    freq=defaultdict(list)
    for r in tabs['frequency']:
        freq[r['dataset'],r['signal'],float(r['threshold']),float(r['gap'])].append(r)
    passed=defaultdict(dict)
    for d in DS:
        profile=defaultdict(list)
        for r in emit.rs.read(report.NAME+d,'transfers',stamp):
            profile[r['arm']].append(r)
        for (s,m,t,rule,g),a in p.SEEN.items():
            baseline=p.key(s,m,t)
            group=profile[a]
            require(len(group)=={'VisA':12,'MVTec':15,'KSDD2':1}[d] and
                    {r['base'] for r in group}=={baseline},'category alignment')
            row=dict(dataset=d,**p.DESIGN[a],new=ids[a]['new'],base=baseline)
            row.update({k:sum(int(r[k]) for r in group) for k in COUNTS})
            # Reserve removed_fp for the score with the normal response offset removed.
            row['corrected_false_alarms']=row.pop('removed_fp')
            for k in ('low_ap','high_ap'):
                row[k]=sum(float(r[k]) for r in group)/len(group)
                row['d_'+k]=row[k]-sum(float(r[k]) for r in profile[baseline])/len(group)
            for prefix,label in (('',''),('ONLY_','offset_'),('REM_','removed_')):
                for k in K:
                    require(label+k not in row,'overlapping score and transfer fields')
                    row[label+k]=float(q[d][prefix+a][k])
                    row[label+'d_'+k]=row[label+k]-float(q[d][prefix+baseline][k])
            for k in ('AP192_strict',p.P3+'_strict','cross_epsilon'):
                row[k.replace(p.P3,'previous')]=int(q[d][a][k])
            for k,v in screen[d,a].items():
                if k not in ('dataset','arm'):
                    row[k]=float(v)
            passed[a][d]=int(row['screen'])
            if rule in ('cap','matched'):
                bag=freq[d,s,t,g]
                require(len(bag)==len(group),'normal calibration')
                for k in ('normal_top','normal_pass','normal_match','normal_ties','disagree'):
                    row[k]=sum(int(r[k]) for r in bag)
                row['empty_reference_top']=sum(int(r['normal_top'])==0 for r in bag)
                target='cap' if rule=='cap' else 'matched'
                require(row['top_n']-row['drop']==sum(int(r[target]) for r in bag),'incorrect top tier')
            require(abs(row['ap']-row['low_ap']-row['high_ap'])<1.e-12
                    and row['gain']-row['loss']==row['d_micro_tp']
                    and row['new_fp']-row['corrected_false_alarms']==row['d_fp'],'displacement accounting')
            tabs['curves'].append(row)
    for a in p.PATHS[1:]:
        tabs['common'].append(dict(**p.DESIGN[a],new=ids[a]['new'],**passed[a],
             both=int(all(passed[a][d] for d in DS[:2])),common=int(all(passed[a][d] for d in DS))))
    require(len(tabs['curves'])==8514 and len(tabs['frequency'])==16632,'all points')


def publish(verify):
    study.install()
    stamp=study.check()
    ids=emit.identity(study,stamp,'P20b',HISTORY)
    known=keyed(ids,'arm')
    require(not any(int(known[k]['new']) for k in p.CHECKS),'P18d witness marked new')
    focus=[*report.FOCUS,*cb.CONTROLS]
    focus.extend(a for (s,m,t,r,g),a in p.SEEN.items() if m=='Min4' and t in (1.125,2.,2.5)
                 and g in ('',0.))
    tabs,scores=emit.standard(report,stamp,ids,focus,('frequency','screens','limits'))
    build(tabs,scores,stamp)
    require(study.check()==stamp,'P20b sources')
    emit.save(tabs,p.OUT,verify)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    publish(ap.parse_args().verify)
