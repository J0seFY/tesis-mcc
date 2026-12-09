"""One official CycleGAN optimization step and one full-resolution forward pass."""
import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path

from experimental.prepare import CONFIG


def arguments(domains, run, configuration):
    cfg = json.loads(CONFIG.with_name("cyclegan.json").read_text())
    condition = next(c for c in cfg["configurations"] if c["id"] == configuration)
    options = dict(dataroot=domains / condition["domain"], name="technical",
                   checkpoints_dir=run, model="cycle_gan", dataset_mode="unaligned",
                   preprocess="crop", crop_size=cfg["crop_size"], netG=cfg["generator"],
                   netD=cfg["discriminator"], num_threads=0, max_dataset_size=1)
    for key in ("batch_size", "gan_mode", "lr", "beta1", "n_epochs", "n_epochs_decay"):
        options[key] = cfg[key]
    for key in ("lambda_A", "lambda_B", "lambda_identity"):
        options[key] = condition[key]
    return [token for key, value in options.items() for token in ("--" + key, str(value))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkout", "domains", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--configuration", default="CG-2")
    args = parser.parse_args()
    repo = args.checkout.resolve()
    revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", repo, "status", "--porcelain"]):
        raise ValueError("El checkout del entrenador tiene cambios locales")
    sys.path.insert(0, str(repo))
    import numpy as np
    import torch
    from PIL import Image
    from data import create_dataset
    from data.base_dataset import get_transform
    from models import create_model
    from options.train_options import TrainOptions

    cli = arguments(args.domains.resolve(), args.output.resolve(), args.configuration)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(stage="technical", revision=revision, torch=str(torch.__version__),
                    python=sys.version, configuration=args.configuration, options=cli, seed=0)
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2))
    sys.argv = [sys.argv[0], *cli]
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    opt = TrainOptions().parse()
    opt.device = torch.device("cpu")
    batch = next(iter(create_dataset(opt)))
    for domain in ("A", "B"):
        if tuple(batch[domain].shape) != (1, 3, opt.crop_size, opt.crop_size):
            raise ValueError(f"Crop inesperado en dominio {domain}")
    model = create_model(opt)
    model.setup(opt)
    model.set_input(batch)
    model.optimize_parameters()
    if not all(math.isfinite(x) for x in model.get_current_losses().values()):
        raise ValueError("Pérdida no finita")
    opt.preprocess = "none"
    opt.no_flip = True
    with Image.open(batch["A_paths"][0]) as image, torch.inference_mode():
        tensor = get_transform(opt)(image.convert("RGB")).unsqueeze(0)
        model.netG_A.eval()
        result = model.netG_A(tensor)
        if tuple(result.shape) != (1, 3, 512, 640) or not torch.isfinite(result).all():
            raise ValueError("Salida inválida a resolución original")
    (args.output / "verified.json").write_text(json.dumps(dict(input=batch["A_paths"][0],
            target=batch["B_paths"][0], output_shape=list(result.shape), optimization_steps=1)))


if __name__ == "__main__":
    main()
