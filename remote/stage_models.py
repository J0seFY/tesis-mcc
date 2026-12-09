"""Run on the destination to cache the specified snapshots and record their commits."""
import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output",type=Path)
args=parser.parse_args()
cfg=json.loads((Path(__file__).resolve().parents[1]/"configs/controlnet.json").read_text())
repos=[cfg["base"], cfg["annotators"], *(v["checkpoint"] for v in cfg["controls"].values())]
existing=args.output.exists()
revisions=json.loads(args.output.read_text()) if existing else {repo:HfApi().model_info(repo).sha for repo in repos}
if not existing:
    with args.output.open("x") as stream:
        json.dump(revisions,stream,indent=2)
for repo in repos:
    snapshot_download(repo,revision=revisions[repo])
