"""Verify the RGB archive and export the thesis split into a new directory."""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from experimental.prepare import CONFIG, boxes


def export(source, output):
    protocol = json.loads(CONFIG.read_text())
    archive = source / "RGB+RGB_labels.zip"
    pattern = re.compile(r"RGB\+RGB_labels/images/(train|val)/([3-7]_frame_\d+)\.jpg")
    rules = json.loads(CONFIG.with_name("flame2_exclusions.json").read_text())
    exclusions = {}
    rows = []
    seen = set()
    names = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp, ZipFile(archive) as bundle:
        root = Path(tmp) / "dataset"
        root.mkdir()
        members = bundle.namelist()
        labels = set()
        for member in sorted(m for m in members if m.startswith("RGB+RGB_labels/images/") and m.endswith(".jpg")):
            match = pattern.fullmatch(member)
            if not match:
                raise ValueError(member)
            original, name = match.groups()
            seq = name.split("_")[0]
            split = protocol["splits"][seq]
            label = f"RGB+RGB_labels/labels/{original}/{name}.txt"
            labels.add(label)
            content = bundle.read(member)
            digest = hashlib.sha256(content).hexdigest()
            if digest in seen or name in names:
                raise ValueError(f"Fotograma duplicado {name}")
            seen.add(digest)
            names.add(name)
            image_path = Path("images", split, name + ".jpg")
            label_path = Path("labels", split, name + ".txt")
            for path in (image_path, label_path):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / image_path).write_bytes(content)
            raw = Path(tmp) / "original.txt"
            lines = bundle.read(label).decode().splitlines()
            if name in rules:
                rule = rules[name]
                index = rule["line"] - 1
                if lines[index] != rule["original"]:
                    raise ValueError(f"Anotación distinta de la exclusión autorizada: {label}")
                lines.pop(index)
                exclusions[name] = dict(source=label, split=split, **rule)
            raw.write_text("\n".join(lines))
            smoke = boxes(raw, "0")
            (root / label_path).write_text("".join(" ".join(map(str, box)) + "\n" for box in smoke))
            rows.append(dict(sequence=seq, split=split, source=member, image=str(image_path),
                             label=str(label_path), sha256=digest, smoke_boxes=len(smoke)))
        if labels != {m for m in members if m.startswith("RGB+RGB_labels/labels/") and m.endswith(".txt")}:
            raise ValueError("Inventario de etiquetas inconsistente")
        if Counter(r["split"] for r in rows) != protocol["counts"] or {r["sequence"] for r in rows} != set(protocol["splits"]):
            raise ValueError("Partición incompleta")
        for i in range(0, len(rows), 100):
            batch = rows[i:i+100]
            report = subprocess.check_output(["sips", "-g", "pixelWidth", "-g", "pixelHeight", "-g", "space",
                *(str(root / r["image"]) for r in batch)], text=True)
            for field, expected in [("pixelWidth", protocol["width"]), ("pixelHeight", protocol["height"]), ("space", "RGB")]:
                if re.findall(r"^  " + field + r": (.*)$", report, re.M) != [str(expected)] * len(batch):
                    raise ValueError(f"Metadato inesperado {field} en lote {i}")
        if exclusions.keys() != rules.keys():
            raise ValueError("Faltan fotogramas con exclusiones autorizadas")
        (root / "exclusions.json").write_text(json.dumps(exclusions, indent=2))
        with (root / "inventory.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        (root / "dataset.yaml").write_text("train: images/train\nval: images/val\ntest: images/test\nnames: [smoke]\n")
        with archive.open("rb") as stream:
            (root / "source.json").write_text(json.dumps(dict(archive=archive.name,
                sha256=hashlib.file_digest(stream, "sha256").hexdigest(), smoke_id=0)))
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
