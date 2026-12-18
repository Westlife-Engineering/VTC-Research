"""Build the signed aggregate inside the run tree and release its identical CSV bytes."""
import argparse
from analysis6 import checked_csv
from common6 import csv_rows, hashfile, load, require
import publish

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--verify',action='store_true')
    verify=args.parse_args().verify
    public=publish.OUT
    publish.OUT=publish.ROOT/'summary'
    publish.summarize(verify)
    cert=load(publish.ROOT/'summary.json')
    for base,spec in cert['outputs'].items():
        src=publish.OUT/(base+'.csv')
        require(hashfile(src)==spec['sha256'],'aggregate changed')
        require(checked_csv(public/src.name,csv_rows(src),verify)==spec,'aggregate export differs')
    print('verified' if verify else 'published',len(cert['outputs']),'tables')
