"""Prepare a sequence-level manifest from an authenticated frame inventory."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import subprocess

CONFIG = Path(__file__).resolve().parents[1] / "configs/flame2.json"


def boxes(label, smoke):
    result = []
    for number, line in enumerate(label.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            cls, *coords = line.split()
            x, y, w, h = map(float, coords)
            if cls not in {"0", "1"} or not all(map(math.isfinite, (x, y, w, h))):
                raise ValueError
            for center, size in ((x, w), (y, h)):
                # Source fire labels have subpixel rounding at image borders.
                tolerance = 1e-6 if cls == smoke else 1e-5
                if size <= 0 or center - size / 2 < -tolerance or center + size / 2 > 1 + tolerance:
                    raise ValueError
        except ValueError as error:
            raise ValueError(f"{label}, línea {number}: caja YOLO inválida") from error
        if cls == smoke:
            result.append([0, x, y, w, h])
    return result


def prepare(root, inventory, smoke, technical):
    protocol = json.loads(CONFIG.read_text())
    records = []
    images = set()
    labels = set()
    counts = Counter()
    with inventory.open(newline="") as stream:
        for row in csv.DictReader(stream):
            seq = row["sequence"]
            split = protocol["splits"][seq]
            image, label = [(root / row[key]).resolve() for key in ("image", "label")]
            for path in (image, label):
                path.relative_to(root.resolve())
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest in images or label in labels:
                raise ValueError(f"Imagen o anotación duplicada: {image}")
            images.add(digest)
            labels.add(label)
            info = subprocess.check_output(
                ["sips", "-g", "pixelWidth", "-g", "pixelHeight", "-g", "space", str(image)],
                text=True)
            props = dict(line.strip().split(": ", 1) for line in info.splitlines()[1:] if ": " in line)
            if (props.get("pixelWidth"), props.get("pixelHeight"), props.get("space")) != (
                    str(protocol["width"]), str(protocol["height"]), "RGB"):
                raise ValueError(f"Formato RGB o dimensiones incorrectas: {image}")
            records.append(dict(sequence=seq, split=split, image=row["image"],
                                sha256=digest, label=row["label"], boxes=boxes(label, smoke)))
            counts[split] += 1
    if not records or (not technical and (counts != protocol["counts"] or
            {r["sequence"] for r in records} != set(protocol["splits"]))):
        raise ValueError(f"Inventario incompleto: {counts}")
    return dict(mode="technical" if technical else "full", smoke_id=smoke,
                protocol=protocol, counts=dict(counts), records=sorted(records, key=lambda r: r["image"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inventory", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--smoke-id", required=True, choices=["0", "1"])
    parser.add_argument("--technical", action="store_true")
    args = parser.parse_args()
    manifest = prepare(args.root, args.inventory, args.smoke_id, args.technical)
    manifest["code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with args.output.open("x") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
