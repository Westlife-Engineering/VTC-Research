"""Two nested, product-disjoint strata of dev3, both still seen-product development."""
import argparse
from collections import Counter
from pathlib import Path

from .data import load_rows
from .data_build import key, require, verify, write


def split(directory):
    path = directory / 'dev3.jsonl'
    verify(path, 'd0f132cca52e31e98efb92e9e7e920115dc8ca23d79cd09868eca5888200d165')
    rows = load_rows(path)
    products = sorted({r['category'] for r in rows}, key=lambda c: key('dev3-fold', c))
    require(len(products) == 24, 'wrong product count')
    for name, subset in [('dev3a', products[:12]), ('dev3b', products[12:])]:
        panel = [r for r in rows if r['category'] in subset]
        write(directory, name, panel)
        print(name, subset, Counter(r['visibility'] for r in panel))


def order_check(directory):
    from .data_controls import control
    from .field_order import validate_menus
    path=directory/'dev3a.jsonl'
    verify(path,'4450a008502a31f02a4a5119239c9e2fe22728b466c7f9ba6d2bde72d998aac4')
    rows=load_rows(path)
    require(len(rows)==197 and all(x['role']=='design' for x in rows),'not the 3a development fold')
    rotated=[control(x,'dev3a_rev') for x in rows]
    validate_menus(rows,rotated)
    write(directory,'dev3a_rev',rotated)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--order-check',action='store_true')
    args=parser.parse_args()
    (order_check if args.order_check else split)(args.directory)
