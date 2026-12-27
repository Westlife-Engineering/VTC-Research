from traybalance.bounds import bound


def test_bounds():
    for source,counts in [([(-1,1),(1,2)],(2,1,1)),([(0,0)],(0,0,0)),
                          ([(2,1),(0,2),(1,3)],(2,0,2)),([(-1,1),(-2,2)],(2,2,2))]:
        row = bound(source)
        assert (row['individual'],row['zero'],row['maximum'])==counts
        assert (row['gap']>0)==(counts[2]==len(source))
