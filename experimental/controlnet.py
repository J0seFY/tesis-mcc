"""Generate one campaign unit from locally staged immutable model snapshots."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from experimental.campaign import image_seed
from experimental.prepare import CONFIG


def train_rows(dataset):
    with (dataset / "inventory.csv").open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "train"]
    protocol = json.loads(CONFIG.read_text())
    if len(rows) != protocol["counts"]["train"]:
        raise ValueError("Inventario incompleto")
    ids = set()
    for row in rows:
        image = dataset / row["image"]
        if (protocol["splits"][row["sequence"]] != "train" or
                image.resolve().parent != (dataset / "images/train").resolve() or
                not image.name.startswith(row["sequence"] + "_frame_") or image.stem in ids or
                hashlib.sha256(image.read_bytes()).hexdigest() != row["sha256"]):
            raise ValueError(image)
        ids.add(image.stem)
    return rows


def generate(dataset, unit, snapshots, output):
    import controlnet_aux
    from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionControlNetImg2ImgPipeline
    from huggingface_hub import snapshot_download
    from PIL import Image
    import torch

    spec = json.loads(CONFIG.with_name("controlnet.json").read_text())
    _, kind, strength, scale = next(c for c in spec["configurations"] if c[0] == unit["configuration"])
    cfg = spec["controls"][kind]
    rows = train_rows(dataset)
    def snapshot(repo):
        import re
        rev = snapshots[repo]
        if not re.fullmatch("[0-9a-f]{40}", rev):
            raise ValueError(f"Revisión sin fijar: {repo}")
        return snapshot_download(repo, revision=rev, local_files_only=True)
    model = ControlNetModel.from_pretrained(snapshot(cfg["checkpoint"]))
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(snapshot(spec["base"]), controlnet=model)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.to("cuda")
    pre = getattr(controlnet_aux, cfg["preprocessor"]).from_pretrained(snapshot(spec["annotators"]))
    output.mkdir(parents=True, exist_ok=False)
    (output / "generation.json").write_text(json.dumps(dict(unit=unit, revisions=snapshots, spec=spec), indent=2))
    images = output / "images/train"
    images.mkdir(parents=True)
    for row in rows:
        src = dataset / row["image"]
        with Image.open(src) as original:
            rgb = original.convert("RGB")
        control = pre(rgb, detect_resolution=512, image_resolution=512)
        if rgb.size != (640,512) or control.size != rgb.size:
            raise ValueError(f"Geometría inesperada: {src}")
        rng = torch.Generator(device="cpu").manual_seed(image_seed(unit["seed"], src.stem))
        result = pipe(image=rgb, control_image=control, height=512, width=640,
                      strength=strength, controlnet_conditioning_scale=scale,
                      generator=rng, **spec["parameters"])
        if result.images[0].size != rgb.size or any(result.nsfw_content_detected or []):
            raise ValueError(f"Salida inválida: {src}")
        result.images[0].save(images / (src.stem + ".png"))
    labels = output / "labels/train"
    labels.parent.mkdir()
    labels.symlink_to(os.path.relpath(dataset / "labels/train", labels.parent))
    (output / "complete.json").write_text(json.dumps(dict(images=len(rows))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "campaign", "revisions", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("dataset_id")
    args = parser.parse_args()
    unit, = [r for r in json.loads(args.campaign.read_text()) if r["dataset_id"] == args.dataset_id]
    generate(args.dataset, unit, json.loads(args.revisions.read_text()), args.output)
