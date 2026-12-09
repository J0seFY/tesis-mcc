"""Prepare blinded synthetic images and inherited smoke-box overlays."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

from experimental.consistency import score


def material(plan, synthetic, output, round_id, prior):
    from PIL import Image, ImageDraw
    if round_id == 2 and (prior is None or score(plan, prior)["status"] != "ampliar"):
        raise ValueError("Segunda ronda sin indicación de ampliación")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        root = Path(directory) / "review"
        root.mkdir()
        with (root / "reviews.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case_id","initial","initial_at","review_at","final"])
            for case in plan["samples"]:
                if case["round"] != round_id:
                    continue
                stem = Path(case["image"]).stem
                case_id = case["case_id"]
                with Image.open(synthetic / "images/train" / (stem+".png")) as source:
                    im = source.convert("RGB")
                im.info.clear()
                im.save(root / (case_id+".png"))
                draw = ImageDraw.Draw(im)
                for line in (synthetic / "labels/train" / (stem+".txt")).read_text().splitlines():
                    cls,x,y,w,h = map(float,line.split())
                    if cls != 0:
                        raise ValueError(stem)
                    draw.rectangle(((x-w/2)*im.width,(y-h/2)*im.height,
                                    (x+w/2)*im.width,(y+h/2)*im.height),outline="yellow",width=2)
                im.save(root / (case_id+"-boxes.png"))
                writer.writerow([case_id,"","","",""])
        root.rename(output)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("plan","synthetic","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--round",type=int,choices=[1,2],default=1)
    parser.add_argument("--prior",type=Path)
    args=parser.parse_args()
    material(json.loads(args.plan.read_text()),args.synthetic,args.output,args.round,args.prior)
