import itertools
import unittest
import numpy as np
from scipy.sparse import csc_matrix
from run import solve_cardinality_milp, greedy, coverage, union, xyz

class CoverageTest(unittest.TestCase):
    def test_greedy_counterexample(self):
        a=csc_matrix([[1,1,0],[1,1,0],[1,0,1],[1,0,1],[0,1,0],[0,0,1]])
        w=np.ones(6)
        sel,r,_=solve_cardinality_milp(a,w,2)
        brute=max(w@union(a,list(s)) for s in itertools.combinations(range(3),2))
        self.assertEqual(r.status,0)
        self.assertEqual(w@union(a,sel),brute)
        self.assertEqual(brute,6)
        self.assertEqual(w@union(a,greedy(a,w,2)),5)

    def test_overlap_not_double_counted_and_no_neighbor(self):
        a=csc_matrix([[1,1],[0,0],[0,1]])
        w=np.array([50.,6.,20.])
        sel,r,_=solve_cardinality_milp(a,w,2)
        self.assertEqual(w@union(a,sel),70)

    def test_radius_in_kilometers(self):
        pts=xyz(np.array([[36.,30.],[36.,30.1],[36.1,30.]]))
        self.assertEqual(coverage(pts,pts[:1],5).toarray().ravel().tolist(),[1,0,0])
        self.assertEqual(coverage(pts,pts[:1],10).toarray().ravel().tolist(),[1,1,0])

if __name__=='__main__':
    unittest.main()
