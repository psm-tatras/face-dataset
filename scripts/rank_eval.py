"""Pairwise ranking evaluation of baselines against our gpt-6-luna grades,
written as a LaTeX table (Family 1 / Family 2).

Gold: the grades in the records files (--grades, e.g. 3K-data/json), per aspect
E=4 H=3 M=2 L=1 N=0; NA = not graded, so the pair is left out for that aspect.
For each M paper and aspect the references are ranked by a method's score and
compared with the gold grades (as in citation-ranker/evaluation_main.py):
    Acc    pairwise accuracy: share of reference pairs with DIFFERENT gold grades
           the method orders the same way (score tie = 0.5; 0.5 = random)
    tau_b  Kendall tau-b (ties handled)
    nDCG   over all graded references, gain 2^g - 1
Missing scores (e.g. no extracted span for that aspect) are ranked last.
Columns Tsk/Mth/Res/Pos: Acc per aspect. Aggregate: the four aspects pooled per
paper (Acc: the pairs of all four aspects pooled; tau_b, nDCG: mean over the
aspects). Every number is a macro average over M papers.

Methods
    Family 1 (extracted aspects): per aspect the <aspect>_sim / <aspect>_bm25
        columns of each similarity CSV (aspect_similarity.py).
    Family 2 (titles and abstracts): title_abstract_sim / _bm25, the same score
        for every aspect.

Usage:
    python scripts/rank_eval.py --grades 3K-data/json \
        --sim 3K-data/aspect-extracted/similarity__scincl.csv \
              3K-data/aspect-extracted/similarity__scibert_scivocab_uncased.csv \
        --out 3K-data/aspect-extracted/rank_eval
Writes <out>.tex (table) and <out>.csv (all numbers, with n_papers per cell).
"""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import pandas as pd

ASPECTS = ["TASK", "METHOD", "RESULT", "POSITIONING"]
SHORT = {"TASK": "Tsk", "METHOD": "Mth", "RESULT": "Res", "POSITIONING": "Pos"}
GRADES = {"E": 4, "H": 3, "M": 2, "L": 1, "N": 0}
NAMES = {"scincl": "SciNCL", "scibert_scivocab_uncased": "SciBERT", "specter2": "SPECTER2",
         "specter2_base": "SPECTER2", "bm25": "BM25"}
MISSING = float("-inf")


# ------------------------------------------------------------------ metrics

def pairwise_counts(scores, grades):
    conc, n = 0.0, 0
    for i, j in combinations(range(len(grades)), 2):
        if grades[i] == grades[j]:
            continue
        n += 1
        if scores[i] == scores[j]:
            conc += 0.5
        elif (scores[i] > scores[j]) == (grades[i] > grades[j]):
            conc += 1.0
    return conc, n


def kendall_tau_b(x, y):
    c = d = tx = ty = 0
    for i, j in combinations(range(len(x)), 2):
        dx, dy = x[i] - x[j], y[i] - y[j]
        if dx == 0 and dy == 0:
            tx += 1
            ty += 1
        elif dx == 0:
            tx += 1
        elif dy == 0:
            ty += 1
        elif (dx > 0) == (dy > 0):
            c += 1
        else:
            d += 1
    n0 = len(x) * (len(x) - 1) // 2
    den = math.sqrt((n0 - tx) * (n0 - ty))
    return (c - d) / den if den > 0 else None


def ndcg(scores, grades):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    ideal = sorted(grades, reverse=True)
    dcg = sum((2 ** grades[i] - 1) / math.log2(k + 2) for k, i in enumerate(order))
    idcg = sum((2 ** g - 1) / math.log2(k + 2) for k, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else None


def block(scores, grades):
    """Metrics of one ranking; missing scores go below every real one."""
    conc, n = pairwise_counts(scores, grades)
    finite = [s for s in scores if s != MISSING]
    floor = (min(finite) - 1.0) if finite else 0.0
    ranked = [s if s != MISSING else floor for s in scores]
    return {"conc": conc, "pairs": n, "acc": conc / n if n else None,
            "tau": kendall_tau_b(ranked, grades) if len(grades) > 1 else None,
            "ndcg": ndcg(ranked, grades) if grades else None}


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


# ------------------------------------------------------------------ inputs

def num(x):
    return MISSING if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def load_gold(folder: Path) -> dict:
    gold = {}
    for f in sorted(folder.glob("*.jsonl")):
        for line in f.open():
            if not line.strip():
                continue
            r = json.loads(line)
            g = {a: GRADES.get(((r.get("aspects") or {}).get(a) or {}).get("grade")) for a in ASPECTS}
            gold[(r["m_id"], r["r_id"])] = g
    return gold


def load_methods(sim_files: list[Path]) -> dict:
    """{(family, name): {(m, r): {aspect: score}}}"""
    methods = {}
    for i, path in enumerate(sim_files):
        df = pd.read_csv(path, dtype={"m_id": str, "r_id": str})
        model = path.stem.split("__", 1)[-1]
        kinds = [("sim", NAMES.get(model, model))] + ([("bm25", "BM25")] if i == 0 else [])
        for col, name in kinds:
            f1, f2 = {}, {}
            for row in df.itertuples(index=False):
                d = row._asdict()
                key = (d["m_id"], d["r_id"])
                f1[key] = {a: num(d.get(f"{a.lower()}_{col}")) for a in ASPECTS}
                ta = num(d.get(f"title_abstract_{col}"))
                f2[key] = {a: ta for a in ASPECTS}
            methods[("Family 1", name)] = f1
            methods[("Family 2", name)] = f2
    return methods


# ------------------------------------------------------------------ evaluation

def per_paper(scores: dict, gold: dict, refs_of: dict) -> dict:
    """{m_id: {aspect: acc, "agg_acc", "agg_tau", "agg_ndcg"}}"""
    out = {}
    for m, refs in refs_of.items():
        res, blocks = {}, {}
        for a in ASPECTS:
            rows = [(r, gold[(m, r)][a]) for r in refs if gold[(m, r)][a] is not None]
            b = block([scores.get((m, r), {}).get(a, MISSING) for r, _ in rows],
                      [g for _, g in rows])
            blocks[a] = b
            res[a] = b["acc"]
        n = sum(blocks[a]["pairs"] for a in ASPECTS)
        res["agg_acc"] = sum(blocks[a]["conc"] for a in ASPECTS) / n if n else None
        res["agg_tau"] = mean(blocks[a]["tau"] for a in ASPECTS)
        res["agg_ndcg"] = mean(blocks[a]["ndcg"] for a in ASPECTS)
        out[m] = res
    return out


# ------------------------------------------------------------------ table

COLS = ASPECTS + ["agg_acc", "agg_tau", "agg_ndcg"]


def latex(table: pd.DataFrame, n_papers: int, n_pairs: int) -> str:
    # best value per column, computed separately within each family
    best = table.groupby("family")[COLS].max()

    def cell(v, c, fam):
        if pd.isna(v):
            return "--"
        s = f"{v:.3f}"
        return f"\\textbf{{{s}}}" if abs(v - best.at[fam, c]) < 5e-4 else s

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{adjustbox}{width=\\columnwidth}",
        "\\begin{tabular}{ll cccc ccc}",
        "\\toprule",
        " & & \\multicolumn{4}{c}{\\textbf{Pairwise Acc.\\ per Aspect}} & "
        "\\multicolumn{3}{c}{\\textbf{Aggregate}} \\\\",
        "\\cmidrule(lr){3-6} \\cmidrule(lr){7-9}",
        " & \\textbf{Method} & " + " & ".join(f"\\texttt{{{SHORT[a]}}}" for a in ASPECTS)
        + " & Acc. & $\\tau_b$ & nDCG \\\\",
        "\\midrule",
    ]
    fams = list(dict.fromkeys(table.family))
    for f_i, fam in enumerate(fams):
        rows = table[table.family == fam]
        for k, (_, r) in enumerate(rows.iterrows()):
            label = f"\\multirow{{{len(rows)}}}{{*}}{{\\textit{{{fam}}}}}" if k == 0 else ""
            lines.append(f"{label} & {r.method} & " + " & ".join(cell(r[c], c, fam) for c in COLS) + " \\\\")
        lines.append("\\midrule" if f_i < len(fams) - 1 else "\\bottomrule")
    lines += [
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\caption{Pairwise ranking accuracy per aspect (\\texttt{Tsk}: Task, \\texttt{Mth}: Method, "
        "\\texttt{Res}: Result, \\texttt{Pos}: Positioning) and aggregate performance, "
        f"macro-averaged over {n_papers:,} main papers ({n_pairs:,} pairs), against gpt-6-luna grades. "
        "\\textit{Family 1} scores each aspect on the extracted aspect spans; \\textit{Family 2} gives "
        "each reference a single score from titles and abstracts, used for every aspect, so its "
        "per-aspect differences come from the aspect's gold grades and from which pairs are graded "
        "(pairs graded NA are excluded). "
        "Aggregate pools the four aspects: Acc.\\ over all their reference pairs, $\\tau_b$ and nDCG "
        "averaged over the aspects. Best value per column within each family in bold.}",
        "\\label{tab:rank-eval}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--grades", type=Path, required=True, help="folder of records *.jsonl (gold)")
    ap.add_argument("--sim", type=Path, nargs="+", required=True,
                    help="similarity__<model>.csv files; BM25 is taken from the first")
    ap.add_argument("--out", type=Path, required=True, help="output path without extension")
    args = ap.parse_args()

    methods = load_methods(args.sim)
    pairs = set().union(*(set(s) for s in methods.values()))
    gold = load_gold(args.grades)
    missing = [p for p in pairs if p not in gold]
    pairs -= set(missing)
    if missing:
        print(f"note: {len(missing)} pairs have no gold grade and are left out")
    refs_of = {}
    for m, r in sorted(pairs):
        refs_of.setdefault(m, []).append(r)
    print(f"{len(refs_of)} M papers, {len(pairs)} pairs")

    rows = []
    for (fam, name), sc in methods.items():
        res = per_paper(sc, gold, refs_of)
        row = {"family": fam, "method": name}
        for c in COLS:
            row[c] = mean(r[c] for r in res.values())
            row[f"n_{c}"] = sum(r[c] is not None for r in res.values())
        rows.append(row)
    table = pd.DataFrame(rows)
    order = {"BM25": 0, "SciBERT": 1, "SPECTER2": 2, "SciNCL": 3}
    table = table.sort_values(by=["family", "method"],
                              key=lambda s: s if s.name == "family" else s.map(lambda x: order.get(x, 9))
                              ).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out.with_suffix(".csv"), index=False, float_format="%.4f")
    args.out.with_suffix(".tex").write_text(latex(table, len(refs_of), len(pairs)))
    print(table[["family", "method"] + COLS].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"wrote {args.out.with_suffix('.tex')} and {args.out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
