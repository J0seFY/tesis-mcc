import tempfile
import unittest
from pathlib import Path
import struct
import zlib
from experimental.prepare import prepare


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


class Preparation(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            header = struct.pack(">IIBBBBB", 640, 512, 8, 2, 0, 0, 0)
            (root / "a.png").write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                + chunk(b"IDAT", zlib.compress(bytes(512 * 1921))) + chunk(b"IEND", b""))
            label = root / "a.txt"
            label.write_text("0 .5 .5 .2 .2\n")
            inventory = root / "index.csv"
            inventory.write_text("sequence,image,label\n6,a.png,a.txt\n")
            manifest = prepare(root, inventory, "1", True)
            self.assertEqual(manifest["counts"], {"val": 1})
            self.assertEqual(manifest["records"][0]["boxes"], [])
            with self.assertRaisesRegex(ValueError, "incompleto"):
                prepare(root, inventory, "1", False)
            label.write_text("1 .5 .5 .2 .2")
            self.assertEqual(prepare(root, inventory, "1", True)["records"][0]["boxes"],
                             [[0, .5, .5, .2, .2]])
            with inventory.open("a") as stream:
                stream.write("7,a.png,a.txt\n")
            with self.assertRaisesRegex(ValueError, "duplicada"):
                prepare(root, inventory, "1", True)
