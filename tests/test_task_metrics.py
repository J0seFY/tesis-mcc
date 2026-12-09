import csv
import math
import tempfile
import unittest
from pathlib import Path
from experimental.task_metrics import olip_index, sadge_v1


class TaskMetrics(unittest.TestCase):
    def test_frozen_calibration(self):
        self.assertEqual(sadge_v1(.6359, 0), 0)
        self.assertAlmostEqual(sadge_v1(.6359+.1918,math.expm1(7.9420+1.7384)),3.1947)
        with self.assertRaises(ValueError):
            sadge_v1(.5,float("nan"))

    def test_object_input_preserves_image_and_box(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = root / "labels/train"
            labels.mkdir(parents=True)
            pairs = [(root/(name+".jpg"), root/"images/train"/(name+".png")) for name in ("a","b")]
            (labels/"a.txt").write_text("0 .5 .4 .3 .2\n0 .2 .3 .1 .1\n")
            (labels/"b.txt").write_text("")
            self.assertEqual(olip_index(pairs,root,root),dict(images=2,objects=2))
            with (root/"objects.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[1]["object_id"],"a:2")
            self.assertEqual(rows[0]["width"],".3")
