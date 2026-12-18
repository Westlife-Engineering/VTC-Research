"""Make the complete, accepted matching tables available without any raw readouts."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=Path(os.environ['R'])/'extension/risk_crossing/effects'
OUT=HERE/'results/effects'


def publish(verify):
    receipt=json.loads((BASE/'accepted.json').read_text())
    if not verify:
        OUT.mkdir(exist_ok=True,parents=True)
    for name,info in receipt['tables'].items():
        if Path(name).name!=name or not name.startswith(('axes','changes','effects')):
            raise ValueError('unregistered table name')
        source=BASE/(name+'.csv')
        data=source.read_bytes()
        with source.open(encoding='utf-8',newline='') as f:
            n=sum(1 for _ in csv.DictReader(f))
        if info!=dict(bytes=len(data),rows=n,sha256=sha256(data).hexdigest()):
            raise ValueError('source drift '+name)
        path=OUT/source.name
        if not verify and not path.exists():
            with path.open('xb') as f:
                f.write(data)
        if path.read_bytes()!=data:
            raise ValueError('publication drift '+name)
    if {p.stem for p in OUT.glob('*.csv')}!=set(receipt['tables']):
        raise ValueError('export inventory')
    print('verified',verify,len(receipt['tables']),receipt['positions'])


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    publish(cli.parse_args().verify)
