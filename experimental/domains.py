"""Build unpaired CycleGAN training trees from the verified FLAME2 export."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from experimental.prepare import CONFIG


def quantile(values, p):
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lower = int(index)
    return ordered[lower] + (index - lower) * (ordered[min(lower + 1, len(ordered)-1)] - ordered[lower])


def build(dataset, output):
    protocol = json.loads(CONFIG.read_text())
    with (dataset / "inventory.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "train"]
    paths = [dataset / r["image"] for r in rows]
    if len(set(paths)) != protocol["counts"]["train"] or len(paths) != len(set(paths)):
        raise ValueError("Inventario de entrenamiento incompleto o duplicado")
    for row, path in zip(rows, paths):
        if (protocol["splits"][row["sequence"]] != "train"
                or path.resolve().parent != (dataset / "images/train").resolve()
                or not path.name.startswith(row["sequence"] + "_frame_")
                or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]):
            raise ValueError(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "domains"
        root.mkdir()
        binary = Path(tmp) / "rms"
        helper = Path(__file__).with_name("luminance.swift")
        subprocess.run(["swiftc", "-O", "-module-cache-path", str(Path(tmp)/"cache"),
                        str(helper), "-o", str(binary)], check=True)
        scores = subprocess.check_output([binary, *paths], text=True).splitlines()
        for row, score in zip(rows, scores, strict=True):
            row["rms"] = float(score)
        thresholds = {}
        for seq in sorted({r["sequence"] for r in rows}):
            group = [r for r in rows if r["sequence"] == seq]
            values = [r["rms"] for r in group]
            low, high = (quantile(values, p) for p in (.33, .67))
            thresholds[seq] = dict(q33=low, q67=high)
            for r in group:
                r["group"] = "L" if r["rms"] <= low else "M" if r["rms"] <= high else "H"
                for target, goal in [("low", "L"), ("high", "H")]:
                    directory = root / target / ("trainB" if r["group"] == goal else "trainA")
                    directory.mkdir(parents=True, exist_ok=True)
                    source = dataset / r["image"]
                    (directory / source.name).symlink_to(os.path.relpath(source, output / directory.relative_to(root)))
        with (root / "domains.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["sequence","image","sha256","rms","group"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        (root / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.dataset, args.output)
