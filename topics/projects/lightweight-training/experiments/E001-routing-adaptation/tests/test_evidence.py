import torch
import unittest
from lt.evidence import add_evidence, Comparison
from lt.host import Adapter, make_slots, slot_info
from lt.routes import Routes


def check_comparison():
    torch.manual_seed(421)
    def example():
        return dict(hw=(4,4),h16=torch.randn(16,4,1280).bfloat16(),
                    z=torch.randn(16,3584).bfloat16())
    q, r = example(), example()
    for feature in ('h16','absolute','h16_local','query','energy','merge','original','map','level','map_local'):
        routes = Routes(q, [r])
        adapter = Comparison(Adapter('m512'),feature)
        slot = make_slots(routes,'wide',4,[4])[-1]
        add_evidence(routes, slot, feature)
        z, x = slot['z'], slot['extra']
        assert slot_info([slot])[0]['extra_sha256']
        h = adapter(z, x)
        assert torch.equal(h,z) and torch.isfinite(x).all()
        h.float().square().sum().backward()
        assert adapter.up.weight.grad.norm()>0
        assert all(p.grad is None for p in adapter.base.parameters())
        add_evidence(routes, slot, feature, 'shift')
        assert torch.equal(slot['extra'], x.roll(2,0))
        add_evidence(routes, slot, feature, 'mean')
        assert torch.equal(slot['extra'],x.mean(0).expand_as(x))
        if feature == 'map':
            slot = make_slots(routes,'wide',16,[4])[-1]
            add_evidence(routes,slot,feature,'within')
            i = slot['idx']
            donors = slot['meta']['donors']
            assert sorted(donors) == list(range(16))
            quad = 2*(i//8) + (i%4//2)
            assert torch.equal(quad,quad[donors])
            assert not torch.equal(i,i[donors])
            torch.nn.init.normal_(adapter.up.weight,0,.01)
            adapter.postmean = True
            post = adapter(torch.zeros_like(slot['z']),slot['extra'])
            assert torch.equal(post,post[0].expand_as(post))
            assert post.abs().sum()>0
        if feature in ('h16','merge'):
            identical = Routes(q,[q])
            add_evidence(identical, slot, feature)
            assert slot['extra'].abs().max() < 1e-4



class TestEvidence(unittest.TestCase):
    def test_comparison(self):
        check_comparison()


if __name__ == '__main__':
    unittest.main()
