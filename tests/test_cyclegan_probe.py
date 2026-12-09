from pathlib import Path
import unittest

from experimental.cyclegan_probe import arguments


class ProbeTest(unittest.TestCase):
    def test_six_conditions(self):
        for i in range(6):
            tokens = iter(arguments(Path("domains"), Path("run"), f"CG-{i+1}"))
            options = dict(zip(tokens, tokens))
            self.assertEqual(options["--dataroot"], "domains/" + ("low" if i < 3 else "high"))
            self.assertEqual(options["--lambda_A"], ("5", "10", "20")[i % 3])
            self.assertEqual(options["--lambda_B"], options["--lambda_A"])
            self.assertEqual(options["--max_dataset_size"], "1")
            self.assertEqual(options["--preprocess"], "crop")
