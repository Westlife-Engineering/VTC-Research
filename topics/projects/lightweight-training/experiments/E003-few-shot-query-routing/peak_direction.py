"""Score-aware direction experiments. Retain the same selected content, raster order and slots."""
import matrix as m
from engine import check
from position_extra import P5


def training(fits,k,kind,*,seed=42,route='wide',modes=P5.MODES):
    check(k in m.BUDGETS and kind in ('t2','t3') and seed in m.SEEDS and route in ('wide','r2')
          and (kind=='t3' or route=='wide') and set(modes)<=set(P5.MODES)
          and len(modes)==len(set(modes))>0,'P5 training')
    lane=[m.newfit(kind,seed,k,route,'AB',tag=route+'_p5_'+s,head='p5',inp=s,fits=fits) for s in modes]
    return m.training_spec(f'P5 {kind} {route} K{k} seed {seed}',
            'Does the peak anomaly quadrant convey more information than a constant, a score permutation, or the selected cell counts?', [lane])


def arms(fits,*,seed=42,controls=True):
    output=[]
    for name,f in sorted(fits.items()):
        s=f['spec']
        if s['seed']!=seed or s.get('head')!='p5':
            continue
        for route in (('wide','r2') if s['type']=='t2' else (s['mode'],)):
            tag=s['type']+'_'+route+'_p5_'+s['input_mode']
            a=m.arm(s['k'],tag,m.fitted(fits,name),route,'AB')
            output.append(a)
            if controls and s['input_mode']=='peak':
                for rule in ('zero','opposite','random'):
                    output.append(dict(a,name=a['name']+'_'+rule,controls=dict(output_mode=rule)))
    check(output and len(output)==len({a['name'] for a in output}), 'empty or duplicate P5')
    return output
