"""Agreement (Cohen's kappa) between two judges on the same (M, R) pairs.

A judge is a folder of either kind:
  - a run folder with records.jsonl, or a folder of runs (e.g. outputs/batches):
    every records.jsonl below it is read; a pair graded in several runs keeps
    the grade of the latest run (run.json created_utc)
  - DeepSeek ground truth: a folder of <m_id>_gt.json files (H/M/L labels on
    TASK, LIMITATION, CONTRIBUTION, METHOD, RESULT)

Only pairs both judges graded are compared, per aspect.

Two of our judges (E/H/M/L/N/NA, e.g. gpt-6-luna vs claude-haiku-5-5):
    kappa      unweighted, all six grades as categories (NA included)
    kappa_w    linear-weighted on the ordinal scale N<L<M<H<E, pairs where
               both judges gave a grade (NA excluded); NA_agree reports how
               often they agree on NA
With --three-level, or when one judge is the ground truth, grades are first
mapped to H/M/L (E,H->H; M->M; L,N,NA->L) and our aspects to the ground
truth's (POSITIONING->LIMITATION, OVERALL->CONTRIBUTION).

Usage:
    python scripts/kappa.py outputs/batches/<luna_run> outputs/batches/<haiku_run>
    python scripts/kappa.py outputs/batches/<run> \\
        /Work/Experiments/seku-crd-citation-processor/citation-ranker/data/evaluation-groundtruth-deepseek/facet_10K
    python scripts/kappa.py J1 J2 --by field --ids outputs/batches/M_ids_for_kappa.txt \\
        --confusion METHOD --out kappa.csv
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

OURS = ["TASK", "METHOD", "RESULT", "POSITIONING", "OVERALL"]
GT_ASPECTS = ["TASK", "METHOD", "RESULT", "LIMITATION", "CONTRIBUTION"]
TO_GT = dict(zip(OURS, GT_ASPECTS))           # our aspect -> ground-truth aspect
SIX = ["E", "H", "M", "L", "N", "NA"]
ORD6 = {"N": 0, "L": 1, "M": 2, "H": 3, "E": 4}
THREE = ["H", "M", "L"]
ORD3 = {"L": 0, "M": 1, "H": 2}
TO3 = {"E": "H", "H": "H", "M": "M", "L": "L", "N": "L", "NA": "L"}


def load_judge(folder: Path) -> tuple[str, dict]:
    """-> (kind, {(m_id, r_id): {"grades": {aspect: grade}, "field": ..., "model": ...}})"""
    gt_files = sorted(folder.glob("*_gt.json"))
    if gt_files:
        pairs = {}
        for f in gt_files:
            for p in json.loads(f.read_text())["pairs"]:
                pairs[(p["m_id"], p["r_id"])] = {"grades": dict(p["labels"]), "field": None,
                                                 "model": "deepseek-gt"}
        return "gt", pairs

    rec_files = sorted(folder.rglob("records.jsonl"))
    if not rec_files:
        raise SystemExit(f"{folder}: no records.jsonl and no *_gt.json files")

    def created(f: Path) -> str:
        run = f.parent / "run.json"
        return json.loads(run.read_text()).get("created_utc", "") if run.exists() else ""

    pairs = {}
    for f in sorted(rec_files, key=created):          # later runs overwrite earlier ones
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if "aspects" not in r:                     # failed / unusable reply
                continue
            grades = {a: v["grade"] for a, v in r["aspects"].items()}
            grades["OVERALL"] = r["overall"]["grade"]
            pairs[(r["m_id"], r["r_id"])] = {"grades": grades, "field": r.get("field"),
                                             "model": r.get("model")}
    return "ours", pairs


def kappa(a: list, b: list, cats: list, order: dict | None = None) -> float:
    """Cohen's kappa; linear weights when `order` maps each category to its rank."""
    if not a:
        return float("nan")
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    obs = np.zeros((k, k))
    for x, y in zip(a, b):
        obs[idx[x], idx[y]] += 1
    exp = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    if order is None:
        w = 1 - np.eye(k)
    else:
        r = np.array([order[c] for c in cats], dtype=float)
        w = np.abs(np.subtract.outer(r, r)) / (r.max() - r.min())
    denom = (w * exp).sum()
    return float(1 - (w * obs).sum() / denom) if denom else float("nan")


def compare(j1: dict, j2: dict, aspects: list[tuple[str, str]], three: bool) -> pd.DataFrame:
    """One row per aspect pair (aspect of judge 1, aspect of judge 2)."""
    rows = []
    for a1, a2 in aspects:
        g1, g2 = [], []
        for key in j1.keys() & j2.keys():
            x, y = j1[key]["grades"].get(a1), j2[key]["grades"].get(a2)
            if x is None or y is None:
                continue
            g1.append(TO3.get(x, x) if three else x)
            g2.append(TO3.get(y, y) if three else y)
        row = {"aspect": a1 if a1 == a2 else f"{a1}->{a2}", "n": len(g1),
               "exact": float(np.mean([x == y for x, y in zip(g1, g2)])) if g1 else float("nan")}
        if three:
            row["kappa"] = kappa(g1, g2, THREE)
            row["kappa_w"] = kappa(g1, g2, THREE, ORD3)
        else:
            row["kappa"] = kappa(g1, g2, SIX)
            both = [(x, y) for x, y in zip(g1, g2) if x != "NA" and y != "NA"]
            row["kappa_w"] = kappa([x for x, _ in both], [y for _, y in both], SIX[:5], ORD6)
            na1 = [x == "NA" for x in g1]
            na2 = [y == "NA" for y in g2]
            row["n_graded"] = len(both)
            row["NA_1"], row["NA_2"] = sum(na1), sum(na2)
            row["NA_agree"] = (float(np.mean([p == q for p, q in zip(na1, na2) if p or q]))
                               if any(na1) or any(na2) else float("nan"))
        rows.append(row)
    return pd.DataFrame(rows)


def confusion(j1: dict, j2: dict, a1: str, a2: str, three: bool) -> pd.DataFrame:
    cats = THREE if three else SIX
    c = Counter()
    for key in j1.keys() & j2.keys():
        x, y = j1[key]["grades"].get(a1), j2[key]["grades"].get(a2)
        if x is not None and y is not None:
            c[(TO3.get(x, x) if three else x, TO3.get(y, y) if three else y)] += 1
    return pd.DataFrame([[c[(r, k)] for k in cats] for r in cats], index=cats, columns=cats)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("judge1", type=Path)
    ap.add_argument("judge2", type=Path)
    ap.add_argument("--three-level", action="store_true",
                    help="map both judges to H/M/L first (automatic against the ground truth)")
    ap.add_argument("--ids", type=Path, metavar="FILE",
                    help="only citing papers listed in FILE (one m_id per line)")
    ap.add_argument("--by", choices=["field"],
                    help="also report per example set (cs / physics / mixed) of judge 1, else judge 2")
    ap.add_argument("--confusion", metavar="ASPECT",
                    help="print the confusion matrix for this aspect (judge 1 rows, judge 2 columns)")
    ap.add_argument("--out", type=Path, metavar="CSV", help="also write the table(s) to CSV")
    args = ap.parse_args()

    kind1, j1 = load_judge(args.judge1)
    kind2, j2 = load_judge(args.judge2)
    if kind1 == kind2 == "gt":
        raise SystemExit("both judges are ground truth")
    if args.ids:
        keep = {l.strip() for l in args.ids.read_text().splitlines() if l.strip()}
        j1 = {k: v for k, v in j1.items() if k[0] in keep}
        j2 = {k: v for k, v in j2.items() if k[0] in keep}

    three = args.three_level or "gt" in (kind1, kind2)
    if kind1 == "gt":
        aspects = [(TO_GT[a], a) for a in OURS]
    elif kind2 == "gt":
        aspects = [(a, TO_GT[a]) for a in OURS]
    else:
        aspects = [(a, a) for a in OURS]

    common = j1.keys() & j2.keys()
    models = lambda j: dict(Counter(v["model"] for v in j.values()))
    print(f"judge 1: {args.judge1}  ({len(j1)} pairs, {len({m for m, _ in j1})} papers; {models(j1)})")
    print(f"judge 2: {args.judge2}  ({len(j2)} pairs, {len({m for m, _ in j2})} papers; {models(j2)})")
    print(f"common:  {len(common)} pairs, {len({m for m, _ in common})} papers"
          f"{'  | grades mapped to H/M/L' if three else ''}")
    if not common:
        raise SystemExit("no pairs in common")

    table = compare(j1, j2, aspects, three)
    tables = [table.assign(group="all")]
    pd.set_option("display.width", 200)
    print("\n" + table.round(3).to_string(index=False))

    if args.by == "field":
        field = {k: (j1[k]["field"] or j2[k]["field"]) for k in common}
        for f in sorted({v for v in field.values() if v}):
            keys = {k for k, v in field.items() if v == f}
            t = compare({k: j1[k] for k in keys}, {k: j2[k] for k in keys}, aspects, three)
            print(f"\n== {f}: {len(keys)} pairs, {len({m for m, _ in keys})} papers")
            print(t.round(3).to_string(index=False))
            tables.append(t.assign(group=f))

    if args.confusion:
        a = args.confusion.upper()
        pair = next(((x, y) for x, y in aspects if a in (x, y)), None)
        if pair is None:
            raise SystemExit(f"unknown aspect {args.confusion}")
        print(f"\nconfusion {pair[0]} (judge 1, rows) vs {pair[1]} (judge 2, columns):")
        print(confusion(j1, j2, *pair, three).to_string())

    if args.out:
        pd.concat(tables).to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
