"""Sampling roster and Wilson decision for the image–annotation audit."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import NormalDist

from experimental.prepare import CONFIG

RULE = json.loads(CONFIG.with_name("consistency.json").read_text())


def quotas(counts, total):
    size = sum(counts.values())
    allocations = {key: n * total // size for key, n in counts.items()}
    ranked = sorted(counts, key=lambda key: (-(counts[key] * total % size), key))
    for key in ranked[:total - sum(allocations.values())]:
        allocations[key] += 1
    return allocations


def roster(inventory, dataset_id, seed):
    protocol = json.loads(CONFIG.read_text())
    with inventory.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "train"]
    groups = {}
    for row in rows:
        seq = row["sequence"]
        if protocol["splits"][seq] != "train":
            raise ValueError("Secuencia ajena al entrenamiento")
        groups.setdefault(seq, []).append(row)
    if len({r["image"] for r in rows}) != len(rows) or len(rows) != protocol["counts"]["train"]:
        raise ValueError("Inventario incompleto o duplicado")
    samples = []
    for round_id in range(1, RULE["max_rounds"] + 1):
        take = quotas({k: len(v) for k, v in groups.items()}, RULE["round_size"])
        for seq, candidates in sorted(groups.items()):
            # Proportional negative/positive subgroups within each sequence.
            by_class = {}
            for r in candidates:
                by_class.setdefault(int(r["smoke_boxes"]) == 0, []).append(r)
            allocation = quotas({k: len(v) for k, v in by_class.items()}, take[seq])
            selected = set()
            for negative, subset in by_class.items():
                def priority(r):
                    key = json.dumps([dataset_id, seed, round_id, r["image"]]).encode()
                    return hashlib.sha256(key).hexdigest()
                for r in sorted(subset, key=priority)[:allocation[negative]]:
                    selected.add(r["image"])
                    samples.append(dict(round=round_id, image=r["image"], sequence=seq,
                                        case_id=priority(r), negative=negative))
            groups[seq] = [r for r in candidates if r["image"] not in selected]
    return sorted(samples, key=lambda r: (r["round"], r["case_id"]))


def decision(invalid, n):
    if n not in (RULE["round_size"], RULE["round_size"] * RULE["max_rounds"]) or not 0 <= invalid <= n:
        raise ValueError("Conteos incompatibles con el protocolo")
    p = invalid / n
    z = NormalDist().inv_cdf((1 + RULE["confidence"]) / 2)
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    margin = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    lower, upper = max(0, center-margin), min(1, center+margin)
    if upper < RULE["threshold"]:
        status = "aprobado"
    elif lower > RULE["threshold"]:
        status = "fallo"
    else:
        status = "ampliar" if n == RULE["round_size"] else "indeterminado"
    return dict(n=n, invalid=invalid, fraction=p, interval=[lower, upper], status=status)


def score(plan, reviews):
    expected = {r["case_id"]: r for r in plan["samples"]}
    counts = Counter()
    seen = set()
    with reviews.open() as stream:
        for r in csv.DictReader(stream):
            case = r["case_id"]
            if case not in expected or case in seen:
                raise ValueError("Caso desconocido o duplicado")
            seen.add(case)
            verdict = r["initial"]
            if verdict == "dudosa":
                first, second = (datetime.fromisoformat(r[key]) for key in ("initial_at", "review_at"))
                if first.utcoffset() is None or second.utcoffset() is None:
                    raise ValueError("Las fechas requieren zona horaria")
                if second.astimezone(timezone.utc) - first.astimezone(timezone.utc) < timedelta(days=RULE["review_days"]):
                    raise ValueError("Revisión anterior a 14 días")
                verdict = r["final"]
            if verdict not in ("válida", "inválida"):
                raise ValueError("Clasificación sin resolver")
            counts[expected[case]["round"]] += int(verdict == "inválida")
    initial = {k for k, v in expected.items() if v["round"] == 1}
    if not initial <= seen:
        raise ValueError("Primera ronda incompleta")
    result = decision(counts[1], len(initial))
    if seen == initial:
        return result
    if result["status"] != "ampliar" or seen != set(expected):
        raise ValueError("Segunda ronda no indicada o incompleta")
    return decision(sum(counts.values()), len(seen))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("sample")
    sample.add_argument("inventory", type=Path)
    sample.add_argument("dataset_id")
    sample.add_argument("seed", type=int)
    sample.add_argument("output", type=Path)
    evaluate = sub.add_parser("score")
    evaluate.add_argument("plan", type=Path)
    evaluate.add_argument("reviews", type=Path)
    args = parser.parse_args()
    if args.command == "sample":
        rows = roster(args.inventory, args.dataset_id, args.seed)
        with args.output.open("x") as stream:
            json.dump(dict(dataset_id=args.dataset_id, seed=args.seed, samples=rows), stream, indent=2)
    else:
        print(json.dumps(score(json.loads(args.plan.read_text()), args.reviews), ensure_ascii=False))
