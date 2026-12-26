import pandas as pd
import pytest

from redistribution.export import decision
from redistribution.recheck import pairing


def test_required_and_best_are_both_mandatory():
    common = dict(arm=['L','M','H','N'],method=['candidate']*4)
    focus = pd.DataFrame(dict(**common,n_controls=[2]*4,fixed_all=[True,True,False,True],
                              gated_all=[True,False,False,True]))
    best = pd.DataFrame(dict(**common,control=['baseline']*4,fixed_support=[False,True,True,True],
                             gated_support=[False,True,True,True]))
    merged = decision(focus,best)
    assert merged.fixed_passed.tolist()==[False,True,False,True]
    assert merged.gated_passed.tolist()==[False,False,False,True]
    with pytest.raises(AssertionError):
        decision(focus,best.iloc[:-1])


def test_recheck_detects_missing_pairs_and_spurious_intervals():
    r = dict(bootstrap_valid='2000',expected_groups='212',paired_groups='212',expected_images='388',
             paired_images='388',group_increased='0',group_decreased='1',group_tied='211',
             image_increased='0',image_decreased='1',image_tied='387',change_groups='1',
             candidate_mean='.18',opponent_mean='.2',delta='-.02',ci_low='',ci_high='')
    pairing(r)
    for replacement in [dict(group_tied='210'),dict(paired_images='387'),dict(ci_low='-.1'),dict(delta='.02')]:
        with pytest.raises(AssertionError):
            pairing(dict(r,**replacement))
