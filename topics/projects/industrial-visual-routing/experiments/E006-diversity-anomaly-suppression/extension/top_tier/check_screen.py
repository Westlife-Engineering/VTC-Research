"""Independently compare the full control screen with the signed split-width calculations."""
from common6 import DS,run_dir,require
import tier
import width_assess as prev
import control_bands as cb
from route_statistics import read_draws,read

if __name__=='__main__':
    prev.study.install()
    stamp=prev.study.check()
    for ds in DS:
        name=prev.NAME+ds
        inputs=prev.study.tag('cal',ds),prev.study.tag('test',ds)
        est,_,_=read_draws(name,ds,prev.p.ARMS,stamp,inputs)
        q,x,_=prev.study.data('test',ds,stamp)
        idx=prev.p.ARMS,prev.p.PATHS,est
        screen=cb.screen(ds,*idx,run_dir(inputs[0])/'cuts.json',q,x)
        bounds=cb.radii(ds,*idx)
        for table,rows in [('limits',bounds),('screens',screen)]:
            raw=[r for r in read(name,table,stamp) if r.get('family','all_controls')=='all_controls']
            require(len(raw)==len(rows) and all({k:str(v) for k,v in row.items()}==prior
                    for row,prior in zip(rows,raw,strict=True)),table+' mismatch')
        print(ds,len(screen),len(bounds),'exact')
