import unittest
from dense_qkvz_peer_trajectory import check_positions


class PeerTrajectory(unittest.TestCase):
    def test_single_request(self):
        self.assertEqual(check_positions(4,[list(range(128,132))]*3),list(range(128,132)))
        self.assertEqual(check_positions(128,[list(range(128))])[0],0)

    def test_wrong_pack_rejected(self):
        for rows, ax in [(4,[[128,129,130,132]]), (4,[[128,129,130,131],[129,130,131,132]]),
                         (2168,[list(range(2168))]), (4,[[0,1,2,3]])]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                check_positions(rows,ax)
