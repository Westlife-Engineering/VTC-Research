def test_subsets():
    from slotqa.pairs import ATTRS,resolve,STATES,gold,derive
    for s in STATES:
        assert resolve(gold(s),ATTRS)==derive(s)
        assert resolve(gold(s),('count','lower'))==derive(s)
        assert resolve(gold(s),('count','upper'))==derive(s)
    assert resolve(gold('ET'),('count','above'))=='multiple'
    assert resolve(dict(count='2',upper='E'),('count','upper'))=='conflict'
    assert resolve(dict(count='?',lower='T'),('count','lower'))=='conflict'
