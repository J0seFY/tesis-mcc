"""Remote evaluation of a complete paired synthetic dataset."""
import argparse
import json
import os
from pathlib import Path
import shutil

from experimental.controlnet import train_rows


def paired(dataset, synthetic):
    from PIL import Image
    rows = train_rows(dataset)
    images = synthetic / "images/train"
    expected = {Path(r["image"]).stem + ".png" for r in rows}
    if {p.name for p in images.iterdir()} != expected:
        raise ValueError("Correspondencia imagen–origen incompleta")
    pairs = []
    for row in rows:
        real = dataset / row["image"]
        fake = images / (real.stem + ".png")
        label = synthetic / "labels/train" / (real.stem + ".txt")
        if label.read_bytes() != (dataset / row["label"]).read_bytes():
            raise ValueError(label)
        with Image.open(fake) as im:
            if im.mode != "RGB" or im.size != (640,512):
                raise ValueError(fake)
            im.verify()
        pairs.append((real, fake))
    return pairs


def metrics(pairs, device):
    import torch
    import lpips
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    from pytorch_fid.fid_score import calculate_fid_given_paths
    from pytorch_msssim import ms_ssim
    model = lpips.LPIPS(net="alex").eval().to(device)
    structural = perceptual = 0.
    with torch.inference_mode():
        for files in pairs:
            tensors = []
            for path in files:
                with Image.open(path) as im:
                    tensors.append(to_tensor(im.convert("RGB")).unsqueeze(0).to(device))
            a,b = tensors
            structural += ms_ssim(a,b,data_range=1.).item()
            perceptual += model(a,b,normalize=True).item()
    dirs = [str(p.parent) for p in pairs[0]]
    return dict(fid=float(calculate_fid_given_paths(dirs, 16, device, 2048, 0)),
                ms_ssim=structural/len(pairs), lpips=perceptual/len(pairs))


def tstr(dataset, synthetic, out, settings, device):
    from ultralytics import YOLO
    import yaml
    if set(settings) != {"batch","optimizer","workers","amp","seed"}:
        raise ValueError("Se requiere la configuración del detector fijada en la prueba técnica")
    layout = out / "layout"
    for split, source in [("train",synthetic),("val",dataset),("test",dataset)]:
        for kind in ("images","labels"):
            dest = layout / kind / split
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(os.path.relpath(source / kind / split, dest.parent))
    spec = layout / "dataset.yaml"
    spec.write_text(yaml.safe_dump(dict(path=str(layout.resolve()),train="images/train",val="images/val",
                                        test="images/test",names={0:"smoke"})))
    model = YOLO("yolo11n.yaml")
    best = -1.
    def select(trainer):
        nonlocal best
        score = float(trainer.metrics["metrics/mAP50-95(B)"])
        if score > best:
            shutil.copyfile(trainer.last, out / "selected.pt")
            best = score
            (out / "selection.json").write_text(json.dumps(dict(epoch=trainer.epoch+1, val_map=score)))
    model.add_callback("on_model_save", select)
    model.train(data=str(spec), project=str(out.resolve()), name="detector", epochs=100, imgsz=640,
                pretrained=False, patience=0, device=device, **settings)
    result = YOLO(out / "selected.pt").val(data=str(spec),split="test",imgsz=640,device=device,
                                          project=str(out.resolve()),name="test",plots=False)
    return dict(map50_95=float(result.box.map),map50=float(result.box.map50))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["validate","metrics","tstr"])
    for key in ("dataset","synthetic","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--detector",type=Path)
    args = parser.parse_args()
    pairs = paired(args.dataset,args.synthetic)
    args.output.mkdir(parents=True,exist_ok=False)
    if args.stage == "validate":
        result = dict(verified_pairs=len(pairs))
    elif args.stage == "metrics":
        result = metrics(pairs,args.device)
    else:
        result = tstr(args.dataset,args.synthetic,args.output,json.loads(args.detector.read_text()),args.device)
    (args.output / "result.json").write_text(json.dumps(result,allow_nan=False))
