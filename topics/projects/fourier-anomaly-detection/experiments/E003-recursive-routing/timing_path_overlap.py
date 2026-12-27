"""Additional post-timing assertions for the R94 schedule intervention."""
from functools import lru_cache

from overlap_check import source_check, source_receipts
import overlap_verify as lookup
import timing_path_more as previous


_receipts = lru_cache(maxsize=1)(source_receipts)


def check_library(arm, product, metadata):
    if arm in lookup.ARMS:
        lookup.check_library(arm,product,metadata)
        source_check(product,metadata,_receipts())
        return
    previous.check_library(arm,product,metadata)


def check_request(row, metadata, *, product, split="A"):
    if row["arm"] in lookup.ARMS:
        lookup.check_request(row,metadata,split=split)
        lookup.check_fit(product,row,metadata)
        assert row["signals"]["cut"]==_receipts()[1][product]["typical"]["rules"]["uen"]["mad"]["cut"]
        return
    previous.check_request(row,metadata)


def match_path(timed, reference, *, repeat=False, split="A"):
    if timed["arm"] in lookup.ARMS:
        lookup.match_path(timed,reference,repeat=repeat,split=split)
        return
    previous.match_path(timed,reference,repeat=repeat)


def check_same(bykey, arms):
    """Compare the intervened schedules to each other on every scale and A image."""
    keys=[a for a in [*lookup.ARMS,lookup.PARENT] if a in arms]
    assert keys and any(a in lookup.ARMS for a in keys)
    for sid in {k for k,a in bykey}:
        left=bykey[sid,keys[0]]
        for a in keys[1:]:
            lookup._same(left,bykey[sid,a],lookup.COMMON)
