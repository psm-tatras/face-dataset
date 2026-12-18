"""Dataset statistics as a LaTeX table: papers per domain, then grades per aspect.

Usage:
    python scripts/dataset_stats.py 3K-data/json                  # every *.jsonl in the folder
    python scripts/dataset_stats.py 3K-data/json --prompt v1.4.3-fewshot
    python scripts/dataset_stats.py 3K-data/json --out outputs/stats_3K.tex

Reads records.jsonl-style files (one M->R pair per line). If a pair occurs in
several files, the record with the latest created_utc / file order wins.

Domain table
    Papers       distinct M papers, by domain (qwen domain files; else the
                 record's own "domain"; else Unknown)
    Refs         graded references per M paper (mean / median)
    Ratio (Med)  median over M papers of graded refs / total bibliography
                 entries (total_bib_entries in paper_index_2024.jsonl)
Aspect table (grades of our prompt)
    Annot.  pairs with a grade (NA = aspect not stated, so not annotated)
    High    E + H      Med  M      Low  L + N        (% of Annot.)
"""

import argparse
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOMAIN_FILES = [ROOT / "10K-data/qwen_domains_5K_1.json", ROOT / "10K-data/qwen_domains_5K_2.json"]
PAPER_INDEX = ROOT.parent.parent / "citation-ranker/data/paper_index_2024.jsonl"
ASPECTS = [("TASK", "Task"), ("METHOD", "Method"), ("RESULT", "Result"),
           ("POSITIONING", "Positioning"), ("OVERALL", "Overall")]
BUCKET = {"E": "High", "H": "High", "M": "Med", "L": "Low", "N": "Low"}
DOMAIN_ORDER = ["Physics", "Computer Science", "Mathematics", "Statistics",
                "Quantitative Biology", "Electrical Engineering and Systems Science",
                "Economics", "Quantitative Finance"]
SHORT = {"Quantitative Biology": "Quant. Biology",
         "Electrical Engineering and Systems Science": "Elec. Eng. \\& Sys. Sci.",
         "Quantitative Finance": "Quant. Finance"}


def load_records(folder: Path, prompt: str | None) -> dict:
    pairs = {}
    for f in sorted(folder.glob("*.jsonl")):
        for line in f.open():
            if not line.strip():
                continue
            r = json.loads(line)
            if prompt and r.get("prompt_version") != prompt:
                continue
            pairs[(r["m_id"], r["r_id"])] = r
    return pairs


def grade(r: dict, aspect: str) -> str | None:
    if aspect == "OVERALL":
        g = (r.get("overall") or {}).get("grade")
    else:
        g = ((r.get("aspects") or {}).get(aspect) or {}).get("grade")
    return None if g in (None, "NA") else g


def n(x: int) -> str:
    return f"{x:,}"


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}" if b else "--"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--prompt", help="only records of this prompt version")
    ap.add_argument("--out", type=Path, help="also write the LaTeX to this file")
    args = ap.parse_args()

    pairs = load_records(args.folder, args.prompt)
    if not pairs:
        sys.exit("no records")
    domains = {}
    for f in DOMAIN_FILES:
        if f.exists():
            domains.update(json.loads(f.read_text()))
    bib = {}
    if PAPER_INDEX.exists():
        for line in PAPER_INDEX.open():
            d = json.loads(line)
            bib[d["paper_id"]] = d.get("total_bib_entries")

    refs = Counter(m for m, _ in pairs)
    dom_of = {}
    for (m, _), r in pairs.items():
        dom_of[m] = domains.get(m) or r.get("domain") or "Unknown"
    by_dom = defaultdict(list)
    for m in refs:
        by_dom[dom_of[m]].append(m)

    def dom_row(name: str, ms: list[str], bold: bool = False) -> str:
        k = [refs[m] for m in ms]
        ratios = [refs[m] / bib[m] for m in ms if bib.get(m)]
        ratio = f"{st.median(ratios):.3f}" if ratios else "--"
        cells = [name, n(len(ms)), pct(len(ms), len(refs)),
                 f"{st.mean(k):.1f} / {st.median(k):g}", ratio]
        if bold:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        return " & ".join(cells) + " \\\\"

    order = [d for d in DOMAIN_ORDER if d in by_dom] + sorted(set(by_dom) - set(DOMAIN_ORDER))
    order.sort(key=lambda d: (d == "Unknown", -len(by_dom[d])))
    lines = [
        "\\begin{table}[!t]",
        "\\centering",
        "\\small",
        "\\begin{adjustbox}{width=0.9\\columnwidth}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "\\textbf{Domain} & \\textbf{Papers} & \\textbf{\\%} & \\textbf{Refs (Mean/Med)} & \\textbf{Ratio (Med)} \\\\",
        "\\midrule",
        *[dom_row(SHORT.get(d, d), by_dom[d]) for d in order],
        "\\midrule",
        dom_row("All", list(refs), bold=True),
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\caption{{Domains of the {n(len(refs))} citing papers graded by gpt-6-luna. Refs: graded "
        "references per paper. Ratio: median share of a paper's bibliography that is graded.}",
        "\\label{tab:dataset-domains}",
        "\\end{table}",
        "",
        "\\begin{table}[!t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{adjustbox}{width=\\columnwidth}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "\\textbf{Aspect} & \\textbf{Annot.} & \\textbf{High} & \\textbf{Med} & \\textbf{Low} \\\\",
        "\\midrule",
    ]
    tot = Counter()
    for key, label in ASPECTS:
        c = Counter(BUCKET[g] for r in pairs.values() if (g := grade(r, key)) in BUCKET)
        a = sum(c.values())
        tot.update(c)
        tot["Annot"] += a
        lines.append(f"{label} & {n(a)} & " + " & ".join(
            f"{n(c[b])} ({pct(c[b], a)}\\%)" for b in ("High", "Med", "Low")) + " \\\\")
    a = tot["Annot"]
    lines += [
        "\\midrule",
        f"\\textbf{{Total}} & \\textbf{{{n(a)}}} & " + " & ".join(
            f"\\textbf{{{n(tot[b])} ({pct(tot[b], a)}\\%)}}" for b in ("High", "Med", "Low")) + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\caption{{Grade distribution of the {n(len(pairs))} citing--cited pairs graded by "
        "gpt-6-luna. Annot.: pairs with a grade for the aspect (NA excluded); "
        "High = E+H, Med = M, Low = L+N, as \\% of Annot.}",
        "\\label{tab:dataset-grades}",
        "\\end{table}",
    ]
    tex = "\n".join(lines) + "\n"
    print(tex)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(tex)
        print(f"% wrote {args.out}", file=sys.stderr)
    missing = sum(1 for m in refs if not bib.get(m))
    if missing:
        print(f"% {missing} papers have no bibliography size; left out of Ratio", file=sys.stderr)


if __name__ == "__main__":
    main()
