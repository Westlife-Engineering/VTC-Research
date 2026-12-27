"""NO00 contract tests. Synthetic rows only."""
def test_opaque():
    from locofields.data import ticket,SAFE
    assert set(SAFE)=={'ticket','category','sha256'}
    assert ticket(dict(sha256='1',name='missing_nut'))==ticket(dict(sha256='1'))
    assert ticket(dict(sha256='2'))!=ticket(dict(sha256='1'))

def test_attributes():
    from locofields.freeze import attributes as a
    assert a('0_nectarines_0_tangerines')==dict(nectarines=0,tangerines=0,total=0)
    assert a('2_nectarines_1_tangerine')==dict(nectarines=2,tangerines=1,total=3)
    assert a('2_missing_nuts')==dict(part='nut',delta=-2)
    assert a('1_additional_long_screw')==dict(part='long_screw',delta=1)
    assert a('missing_pushpin')==dict(part='pushpin',direction='missing')
    assert a('empty_bottle')==dict(fill='empty')
    assert a('wrong_fill_level_not_enough')==dict(fill='low')
    assert not a(None) and not a('1_very_short_screw')

def test_direction():
    from locofields.check import direction
    assert direction('missing_pushpin','An extra pin in the top row')=='opposite'
    assert direction('1_missing_nut','A missing screw')=='unresolved'
    assert direction('1_missing_washer','The washer is missing.')=='same'
    assert direction('wrong_fill_level_too_much','The liquid level is too low')=='opposite'
    assert direction('empty_bottle','The liquid level is too low')=='unresolved'
    assert direction('1_additional_pushpin','Missing or extra pins')=='unresolved'
    assert direction('wrong_fill_level_too_much','A scratch above the label')=='unresolved'
