import unittest
from experimental.consistency import decision, quotas


class Consistency(unittest.TestCase):
    def test_wilson(self):
        result = decision(10, 100)
        self.assertAlmostEqual(result["interval"][0], 0.055229, places=5)
        self.assertAlmostEqual(result["interval"][1], 0.174366, places=5)
        self.assertEqual(result["status"], "ampliar")
        self.assertEqual(decision(20, 200)["status"], "indeterminado")
        self.assertEqual(decision(0, 100)["status"], "aprobado")
        self.assertEqual(decision(30, 100)["status"], "fallo")

    def test_allocation(self):
        self.assertEqual(quotas({"3":291,"4":291,"5":259}, 100), {"3":35,"4":34,"5":31})
