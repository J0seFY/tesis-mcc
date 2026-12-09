import unittest
from experimental.campaign import matrix, image_seed


class CampaignTest(unittest.TestCase):
    def test_inventory(self):
        rows = matrix(0,[1,2,3])
        self.assertEqual(len({r['dataset_id'] for r in rows}),56)
        self.assertEqual(sum(r['stage']=='definitive' for r in rows),42)
        self.assertEqual(image_seed(1,'a'),image_seed(1,'a'))
        self.assertNotEqual(image_seed(1,'a'),image_seed(1,'b'))
        with self.assertRaises(ValueError):
            matrix(0,[1,1,2])
