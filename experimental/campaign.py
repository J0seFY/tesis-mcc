"""Prepare a portable campaign manifest without importing ML libraries."""
import argparse
import hashlib
import json
from pathlib import Path

from experimental.prepare import CONFIG


def image_seed(seed, image_id):
    digest = hashlib.sha256(json.dumps([seed, image_id]).encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def matrix(pilot_seed, seeds):
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Se requieren tres semillas definitivas distintas")
    cg = json.loads(CONFIG.with_name("cyclegan.json").read_text())
    sd = json.loads(CONFIG.with_name("controlnet.json").read_text())
    conditions = [c["id"] for c in cg["configurations"]] + [c[0] for c in sd["configurations"]]
    return [dict(dataset_id=f"{stage}-{condition}-{seed}", stage=stage, configuration=condition, seed=seed)
            for stage, values in [("pilot", [pilot_seed]), ("definitive", seeds)]
            for condition in conditions for seed in values]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-seed", type=int, required=True)
    parser.add_argument("--seeds", nargs=3, type=int, required=True)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = matrix(args.pilot_seed, args.seeds)
    with args.output.open("x") as stream:
        json.dump(rows, stream, indent=2)
