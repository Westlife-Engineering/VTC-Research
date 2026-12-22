"""Check BF16 storage independently of worker-level memory peaks."""
from math import prod
from pathlib import Path
import csv
import json
from seven import CFG7, OUT, ROOT, read, sha, dump


def tensors(model):
    tensors={}
    for file in sorted(Path(CFG7[model]).glob('*.safetensors')):
        with file.open('rb') as f:
            header=json.loads(f.read(int.from_bytes(f.read(8),'little')))
        header.pop('__metadata__',None)
        for name,entry in header.items():
            assert name not in tensors and entry['dtype']=='BF16'
            a,b=entry['data_offsets']
            assert b-a==2*prod(entry['shape'])
            tensors[name]=entry['shape']
    return tensors


def main():
    shapes=tensors('vanilla')
    assert shapes and shapes==tensors('fourier')
    weights=sum(map(prod,shapes.values()))
    old=Path(read('../resolved.json')['root'])
    with open('../results/evidence_inventory.csv') as f:
        assert sha(old/'before-reschedule.txt')==next(r['sha256'] for r in csv.DictReader(f)
                                                     if r['path']=='before-reschedule.txt')
    rows=[]
    for stage,path in [('single','../results/resource_usage.csv'),('three','../results/mmad/workers.csv'),
                       ('extra',OUT/'workers.csv')]:
        with open(path) as f:
            workers=[r for r in csv.DictReader(f) if r.get('scope','worker')=='worker' and
                     (stage=='single' or r['phase']=='blocks')]
        for key in ('Fourier','base'):
            selected=[r for r in workers if (r.get('method',r.get('model_group')).lower()=='fourier')==(key=='Fourier')]
            peaks={}
            for field in ('peak_allocated','peak_reserved'):
                values=[float(r.get(field,r.get(field+'_bytes')))/2**20 for r in selected]
                peaks[field+'_min_MiB']=min(values)
                peaks[field+'_max_MiB']=max(values)
            rows.append(dict(stage=stage,group=key,workers=len(selected),BF16_elements=weights,
                             weight_MiB=2*weights/2**20,**peaks))
    with (OUT/'memory.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    dump(ROOT/'tensor-audit.json',dict(tensors=len(shapes),parameters_stored=weights,all_BF16=True,
                                      matching_names_shapes=True))


if __name__=='__main__':
    main()
