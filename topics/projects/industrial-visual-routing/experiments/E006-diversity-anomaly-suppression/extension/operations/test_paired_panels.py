import unittest
import numpy as np
import paired_panels as p


class TestAggregate(unittest.TestCase):
    def population(self):
        a=np.array([[0,1,1,0,0],[0,1,2,1,0],[0,1,3,1,1],[0,1,5,1,1],
                    [0,2,6,0,0],[1,2,7,0,0],[1,2,8,1,1]],np.int32)
        raw=np.array([[1,3,4],[1,3,4],[1,3,8],[2,3,4],[0,3,4],[1,2,4],[7,3,8]],np.uint32)
        x=np.zeros((len(a),3,len(p.FIELDS)),np.int16)
        x[:,:,0]=np.array([1100,1100,1200,1200,1000,999,1001])[:,None]
        x[:,1,0]+=25
        x[:,:,7]=x[:,:,0]+150
        return p.Population(a,raw,x)

    def test_adjacent(self):
        c=self.population()
        self.assertEqual(c.length.tolist(),[3,3,3,1,1,2,2])
        self.assertEqual(c.radius.tolist(),[0,1,0,0,0,0,0])
        self.assertEqual(c.robust.tolist(),[3,3,3,1,0,0,1])
        self.assertEqual(c.best(c.pos),2)
        self.assertEqual(c.majority[0].tolist(),[0,3,6])
        self.assertEqual(c.majority[1].tolist(),[2,3,6])

    def test_three_dataset_keys(self):
        c=self.population()
        z=c.summary(c.pos)
        self.assertEqual(z['positions'],7)
        self.assertEqual(z['distinct'],6)
        self.assertEqual(z['at_half'],1)
        self.assertEqual(z['strict'],5)
        self.assertEqual(z['strict_drop_both'],3)
        self.assertEqual(z['distinct_strict'],4)
        self.assertEqual(z['ties'],2)
        self.assertEqual(c.record(4)['minimum'],1000)

    def test_packed_counts(self):
        mask=np.packbits(np.tile(np.arange(2000)<1101,(2,1)),axis=1)
        y=np.full((2,24),1399,np.int16)
        x=np.array([[1101,1300,1399,1200,1250,1600,99,1399]]*2,np.int16)
        p.verify_counts(x,y,mask,0)
        mask[1,-1]^=1
        with self.assertRaises(Exception):
            p.verify_counts(x,y,mask,0)

    def test_lexical_not_hash(self):
        a=np.array([[2**32-1,0,5],[0,2**32-1,5],[0,2**32-1,5],[2**32-1,0,1]],np.uint32)
        first,shared=p.ordinal(a)
        self.assertEqual(first.tolist(),[0,1,3])
        self.assertEqual(shared[1],shared[2])
        self.assertNotEqual(shared[0],shared[3])

    def test_missing_state(self):
        c=self.population()
        empty=np.array([],np.int32)
        self.assertEqual(len(p.ranges(c.axis,c.line,c.state,empty)[0]),0)
        self.assertEqual(p.ranges(c.axis,c.line,c.state,c.pos[[0,2]])[1].tolist(),[0,2])


if __name__=='__main__':
    unittest.main()
