"""Controls for sparse adaptation at matched length, reference use and exposure."""
import matrix as m
import engine as e


OTHER = ('pool','div')
TRAINED = ('full','single','wide',*OTHER)
DEPLOY = {'single':('wide','A'), 'wide':('wide','AB'),
          'pool':('pool',''), 'div':('div',''), 'r2':('r2','AB')}
EXISTING = {
    ('full','single'):'ct_full_wide_a', ('full','wide'):'ct_full_wide_ab',
    ('full','r2'):'ct_full_r2_ab', ('single','single'):'ct_single_a',
    ('single','wide'):'ct_single_ab', ('wide','single'):'ct_wide_on_a',
    ('wide','wide'):'t3_wide_p0', ('wide','r2'):'ct_wide_on_r2',
}


def train(fits,seed=42):
    jobs=[[m.newfit('t3', seed, k, mode, '', tag=mode, fits=fits) for mode in OTHER]
          for k in m.BUDGETS]
    return m.training_spec('Matched training on pooled and diversity layouts',
        'Can reference-free compression at the same length reproduce adaptation to anomaly-ranked inputs?',jobs)


def cell(k, train, deploy):
    e.check(k in m.BUDGETS and train in TRAINED and deploy in DEPLOY, 'layout')
    return f'k{k}.' + EXISTING.get((train,deploy), f'layout_{train}_on_{deploy}')


def cells(k):
    # The extra R2 deployment tests transfer from unrelated selections.
    for training in TRAINED:
        for deploy in DEPLOY:
            if training!='single' or deploy!='r2':
                yield training,deploy,cell(k,training,deploy)


def evaluate(fits,k,seed=42):
    out=[]
    for training, deploy, name in cells(k):
        if (training,deploy) in EXISTING:
            continue
        tag='wide_p0' if training=='wide' else training
        budget=256 if training=='full' else k
        src=f't3-k{budget}-{tag}-s{seed}'
        info=fits[src]
        spec=info['spec']
        expected=('full','') if training=='full' else DEPLOY[training]
        e.check(info['final']['step']==96 and (spec['mode'],spec['which'])==expected and
                spec['type']=='t3' and spec['k']==budget and spec['seed']==seed and
                not spec.get('head') and spec.get('position')=='p0' and
                spec['parent_sha256']==fits[f't1-s{seed}']['final']['sha256'], 'unmatched endpoint')
        mode,which=DEPLOY[deploy]
        out.append(m.arm(k,name.split('.')[1],m.fitted(fits,src),mode,which))
    e.check(len(out)==16, 'wrong number of new deployments')
    return out


def contrasts(available):
    """Give each interaction a fixed sign: the benefit of training Wide on Wide minus that on a control."""
    pairs=[]
    groups={}
    names=set(available)
    for k in m.BUDGETS:
        def a(train,deploy):
            return cell(k,train,deploy)

        def pair(x,y):
            if x in names and y in names and (x,y) not in pairs:
                pairs.append((x,y))

        for train in ('single',*OTHER):
            for fitted in (a('wide','wide'),f'k{k}.t3_r2_p0'):
                pair(a(train,train),fitted)
        for control in OTHER:
            for deploy in DEPLOY:
                pair(a('full',deploy),a(control,deploy))
                pair(a(control,deploy),a('wide',deploy))
                pair(a(control,deploy),a('single',deploy))
            for train in ('single','wide'):
                armset=[a(control,control),a(train,control),a(control,train),a(train,train)]
                if set(armset)<=names:
                    groups[f'k{k}.{train}_vs_{control}']=armset
                    pair(armset[0],armset[2])
                    pair(armset[1],armset[3])
            pair(f'k{k}.{control}', a('full',control))
            pair(f'k{k}.{control}', a(control,control))
    return dict(pairs=pairs,groups=groups,controls=[],coverage=[])
