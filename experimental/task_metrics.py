"""Remote adapters for aligned SADGE, frozen SDQM regression and OLIP input."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from experimental.evaluate import paired


def sadge_v1(appearance, inliers):
    """Released calibration in Appendix A of arXiv:2605.22467v1."""
    if not math.isfinite(appearance) or not -1.00001 <= appearance <= 1.00001:
        raise ValueError("Similitud de apariencia inválida")
    if not math.isfinite(inliers) or inliers < 0:
        raise ValueError("Conteo geométrico inválido")
    a = (appearance - 0.6359) / 0.1918
    g = (math.log1p(inliers) - 7.9420) / 1.7384
    return 1.8548 * a + 1.3399 * g * a


def sadge(pairs, output):
    from sadge.metrics import parse_metrics
    from sadge.seeding import set_experiment_seed
    import torch

    set_experiment_seed()
    _, metrics, _ = parse_metrics("all")
    values = {}
    for component, token in [("appearance", "dinov3"), ("inliers", "mast3r")]:
        candidates = [(name, cls, device) for name, cls, device in metrics
                      if token in (name + cls.__name__).lower()]
        if len(candidates) != 1:
            raise ValueError(f"El registro oficial debe identificar exactamente un componente {token}: {candidates}")
        name, cls, needs_device = candidates[0]
        model = cls(torch.device("cuda")) if needs_device else cls()
        with (output / f"{component}.csv").open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image_id", name])
            scores = []
            for original, generated in pairs:
                value = float(model.compute(original, generated))
                if not math.isfinite(value):
                    raise ValueError(original)
                scores.append(value)
                writer.writerow([original.stem, value])
        values[component] = fmean(scores)
        del model
        torch.cuda.empty_cache()
    return dict(**values, sadge=sadge_v1(**values), pairs=len(pairs), calibration="2605.22467v1")


def olip_index(pairs, synthetic, output):
    with (output / "objects.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["object_id","image","category","x_center","y_center","width","height"])
        count = 0
        for real, fake in pairs:
            label = synthetic / "labels/train" / (real.stem + ".txt")
            for number, line in enumerate(label.read_text().splitlines(), 1):
                cls, x, y, w, h = line.split()
                if cls != "0":
                    raise ValueError(label)
                writer.writerow([f"{real.stem}:{number}", fake.relative_to(synthetic), "smoke", x,y,w,h])
                count += 1
    return dict(images=len(pairs), objects=count)


def predict_sdqm(record, estimator, scaler, features):
    import pandas as pd
    if not features or len(set(features)) != len(features):
        raise ValueError("Esquema de variables inválido")
    values = [float(record[name]) for name in features]
    if not all(map(math.isfinite, values)):
        raise ValueError("Submétricas no finitas")
    frame = pd.DataFrame([values], columns=features)
    transformed = scaler.transform(frame) if scaler is not None else frame
    score, = estimator.predict(transformed)
    if not math.isfinite(score):
        raise ValueError("Predicción no finita")
    return float(score)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    for stage in ("sadge","olip-index"):
        sub = subs.add_parser(stage)
        for key in ("dataset","synthetic","output"):
            sub.add_argument(key,type=Path)
    sd = subs.add_parser("sdqm-predict")
    for key in ("submetrics","model","features","output"):
        sd.add_argument(key,type=Path)
    sd.add_argument("--scaler",type=Path)
    args = parser.parse_args()
    if args.stage == "sdqm-predict":
        import joblib
        with args.submetrics.open() as stream:
            record, = csv.DictReader(stream)
        model = joblib.load(args.model)
        scaler = joblib.load(args.scaler) if args.scaler else None
        features = json.loads(args.features.read_text())
        result = dict(sdqm=predict_sdqm(record,model,scaler,features), features=features,
                      model_sha256=digest(args.model), submetrics_sha256=digest(args.submetrics),
                      scaler_sha256=digest(args.scaler) if args.scaler else None)
        args.output.mkdir(parents=True,exist_ok=False)
    else:
        pairs = paired(args.dataset,args.synthetic)
        args.output.mkdir(parents=True,exist_ok=False)
        result = (sadge(pairs,args.output) if args.stage == "sadge"
                  else olip_index(pairs,args.synthetic,args.output))
    (args.output/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False))
