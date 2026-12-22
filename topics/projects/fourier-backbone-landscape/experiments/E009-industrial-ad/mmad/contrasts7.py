"""Supplementary post-hoc group means and differences of paired reference effects."""
import numpy as np
import stats
from seven import FULL, OUT, ALL, AVERAGE, manifest


def main():
    cohort=manifest()
    p=stats.load_predictions(cohort,FULL/'predictions')
    assert not any(x['missing_count'] for x in p.coverage.values())
    scores=stats.bootstrap_points(cohort,p)[:,:,:,0,:]
    assert np.isfinite(scores).all()
    rows=[]
    for i,source in enumerate(('ALL',*stats.SOURCES)):
        def s(arm):
            return scores[:,i,:,stats.ARM_NAMES.index(arm)]
        change=s('C-F')-s('O-F')
        pairs=[('C-F minus O-V',s('C-F')-s('O-V')),('C-F minus O-F',change),
               ('C-F minus Z-V',s('C-F')-s('Z-V')),
               ('C-O Fourier minus DivPrune',change-(s('C-D')-s('O-D'))),
               ('C-O Fourier minus VisionSelector',change-(s('C-S')-s('O-S')))]
        for name,draws in pairs:
            old=draws[:,:3].mean(axis=1)
            new=draws[:,3:7].mean(axis=1)
            for endpoint,delta in [*zip((*ALL,AVERAGE),draws.T),('Previous three',old),('Added four',new),
                                   ('Added four minus previous three',new-old)]:
                rows.append(dict(source=source,comparison=name,endpoint=endpoint,unit='percentage_points',
                                 **stats.interval(delta)))
    stats.write_csvs(OUT,{'exploratory_contrasts':rows})


if __name__=='__main__':
    main()
