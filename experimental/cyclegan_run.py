"""Train an official CycleGAN and apply epoch 200 G_A to all training frames."""
import argparse
import json
import os
from pathlib import Path
import random
import runpy
import subprocess
import sys

from experimental.controlnet import train_rows
from experimental.cyclegan_probe import arguments
from experimental.prepare import CONFIG


def run(args):
    import numpy as np
    import torch
    from PIL import Image
    unit, = [u for u in json.loads(args.campaign.read_text()) if u["dataset_id"] == args.dataset_id]
    repo = args.checkout.resolve()
    revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if revision != args.revision or subprocess.check_output(["git", "-C", repo, "status", "--porcelain"]):
        raise ValueError("Checkout distinto de la revisión fijada o modificado")
    rows = train_rows(args.dataset)
    out = args.output.resolve()
    cfg = json.loads(CONFIG.with_name("cyclegan.json").read_text())
    options = arguments(args.domains.resolve(), out, unit["configuration"])
    opts = dict(zip(options[::2], options[1::2]))
    del opts["--max_dataset_size"]
    opts["--name"] = unit["dataset_id"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "generation.json").write_text(json.dumps(dict(unit=unit, revision=revision, options=opts), indent=2))
    random.seed(unit["seed"])
    np.random.seed(unit["seed"] % 2**32)
    torch.manual_seed(unit["seed"])
    sys.path.insert(0, str(repo))
    sys.argv = ["train.py", *(v for pair in opts.items() for v in pair)]
    runpy.run_path(str(repo / "train.py"), run_name="__main__")
    from models import networks
    from torchvision.transforms.functional import to_tensor
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = networks.define_G(3, 3, 64, cfg["generator"], norm="instance", use_dropout=False)
    checkpoint = out / unit["dataset_id"] / f"{cfg['generation_epoch']}_net_G_A.pth"
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    net.to(device).eval()
    images = out / "images/train"
    images.mkdir(parents=True)
    with torch.inference_mode():
        for row in rows:
            src = args.dataset / row["image"]
            with Image.open(src) as im:
                x = to_tensor(im.convert("RGB")).unsqueeze(0).to(device) * 2 - 1
            y = net(x)
            if tuple(y.shape) != (1,3,512,640) or not torch.isfinite(y).all():
                raise ValueError(src)
            pixels = ((y[0].clamp(-1,1) + 1) * 127.5).round().byte().permute(1,2,0).cpu().numpy()
            Image.fromarray(pixels).save(images / (src.stem + ".png"))
    labels = out / "labels/train"
    labels.parent.mkdir()
    labels.symlink_to(os.path.relpath(args.dataset / "labels/train", labels.parent))
    (out / "complete.json").write_text(json.dumps(dict(images=len(rows))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset","domains","campaign","checkout","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("revision")
    parser.add_argument("dataset_id")
    run(parser.parse_args())
