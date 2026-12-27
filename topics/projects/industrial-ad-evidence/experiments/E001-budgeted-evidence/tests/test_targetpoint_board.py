def test_board_order():
    import torch
    from targetpoint.board import indices
    order=indices('cpu')
    assert order.sort().values.tolist()==list(range(240))
    for j in range(15):
        y,x=divmod(j,5)
        for k in range(16):
            i,l=divmod(k,4)
            assert order[j*16+k].item()==(4*y+i)*20+4*x+l

def test_patch_rotation():
    import torch
    from targetpoint.board import indices,reset_rotation
    # Each merged cell contains the four patch positions, in 2x2 order.
    tile=torch.tensor([(y*2+a,x*2+b) for y in range(4) for x in range(4) for a in range(2) for b in range(2)])
    order=indices('cpu')
    rot=reset_rotation(tile,order)
    expected=torch.tensor([((2*y+a)%8,(2*x+b)%8) for y in range(12) for x in range(20)
                           for a in range(2) for b in range(2)])
    assert torch.equal(rot,expected)
    assert torch.equal(rot.view(240,4,2)[order].reshape(-1,2),tile.repeat(15,1))
