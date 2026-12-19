# FACET: aspect-graded citation relations

FACET describes **how** a cited paper (R) relates to the paper that cites it (M), not just
**whether** it is relevant. Every M→R pair is graded on four aspects and overall:

| Aspect | Question answered |
|---|---|
| **Task** | How does R bear on the specific problem M sets out to solve? |
| **Method** | How does R bear on M's approach (model, algorithm, technique, resource)? |
| **Result** | How do R's findings bear on what M reports finding? |
| **Positioning** | Does R state the gap or limitation M addresses, or what M positions itself against? |
| **Overall** | How relevant is R to M as a whole? |

Grades are directional (how R bears on M) and each aspect is graded independently.

Full definitions and decision rules: [`../docs/aspect-definitions.md`](../docs/aspect-definitions.md).

## Purpose

Citation recommenders and scientific retrievers usually return a single relevance score.
That score is dominated by topical (task) similarity and hides the *reason* a reference
matters: a shared method, a comparable result, or the gap a paper responds to. FACET is
built to

- **evaluate** retrieval and citation-recommendation models per aspect, not only on overall relevance;
- **train** aspect-aware rankers and explanation models (every grade comes with a short justification);
- **analyse** citation behaviour across fields, e.g. how often papers cite for method rather than task;
- **study** LLM-as-judge reliability on scientific relations (the same pairs can be re-graded by other judges).

## At a glance

| | |
|---|---|
| Main papers (M) | **4,546** |
| Graded M→R pairs | **92,246** |
| Distinct cited papers (R) | **58,295** |
| Distinct papers overall (M ∪ R) | 62,233 (608 papers appear as both M and R) |
| Graded judgments (non-NA) | **405,246** |
| Graded references per M | mean 20.3, median 24 (at most 25) |
| Share of M's bibliography graded | median 0.50 |
| Judge | gpt-6-luna, few-shot prompt |
| Grading input | titles and abstracts of M and R |
| Full texts | available for all 4,546 M and 58,293 of 58,295 R |

### Domains of the main papers

| Domain | Papers | % | Refs per paper (mean / median) |
|---|---:|---:|---|
| Physics | 2,954 | 65.0 | 20.3 / 25 |
| Computer Science | 1,527 | 33.6 | 20.6 / 23 |
| Mathematics | 61 | 1.3 | 13.0 / 10 |
| Quantitative Biology | 4 | 0.1 | 15.0 / 14.5 |
| **All** | **4,546** | 100.0 | 20.3 / 24 |

### Grade scale

| Grade | E | H | M | L | N | NA |
|---|---|---|---|---|---|---|
| Value | 4 | 3 | 2 | 1 | 0 | — |
| Meaning | Essential: M uses, extends or adopts R | High: directly comparable | Medium: indirect but real link | Low: same broad area only | None: present in both but unrelated | Aspect not stated in M's or R's abstract |

### Grade distribution (all 92,246 pairs)

| Aspect | E | H | M | L | N | NA |
|---|---:|---:|---:|---:|---:|---:|
| Task | 1 | 15,987 | 51,916 | 21,539 | 2,785 | 18 |
| Method | 1,045 | 7,381 | 33,799 | 37,326 | 8,070 | 4,625 |
| Result | 212 | 5,338 | 38,892 | 21,756 | 23,031 | 3,017 |
| Positioning | 31 | 2,981 | 14,690 | 4,214 | 22,006 | 48,324 |
| Overall | 890 | 11,422 | 53,242 | 25,077 | 1,615 | 0 |

Collapsed to three bands (High = E+H, Med = M, Low = L+N, as % of non-NA grades):

| Aspect | Graded | High | Med | Low |
|---|---:|---:|---:|---:|
| Task | 92,228 | 17.3% | 56.3% | 26.4% |
| Method | 87,621 | 9.6% | 38.6% | 51.8% |
| Result | 89,229 | 6.2% | 43.6% | 50.2% |
| Positioning | 43,922 | 6.9% | 33.4% | 59.7% |
| Overall | 92,246 | 13.3% | 57.7% | 28.9% |
| **All** | **405,246** | **11.2%** | **47.5%** | **41.3%** |

Positioning is graded for less than half of the pairs, because abstracts often do not state
a limitation or motivation.

### How the aspects relate

Spearman correlations between aspect grades average **0.45** (range 0.36–0.60), so the
aspects are related but distinct. Overall follows Task most closely (ρ = 0.79), then
Method and Result (0.63 each) and Positioning (0.48). Full matrix:
[`aspect_correlation.tex`](aspect_correlation.tex) / [`.csv`](aspect_correlation.csv).

### Judge agreement

On a 20,124-pair subset re-graded by a second judge (Claude Haiku), linear-weighted Cohen's
κ is 0.54 (Task), 0.49 (Method), 0.46 (Result), 0.48 (Positioning) and 0.50 (Overall).

## Files

| Path | Contents |
|---|---|
| `json/<run>__<prompt>__records.jsonl` | The graded pairs, one JSON record per line (10 files, 92,246 records). |
| `M_ids.txt`, `R_ids.txt` | Sorted arXiv ids of the 4,546 main and 58,295 cited papers, one per line. |
| `M_ids.zip`, `R_ids.zip` | Parsed full texts, one `<arxiv_id>.json` per paper: metadata, abstract, sections, bibliography. `R_ids.zip` holds 58,293 papers. |
| `R_ids_missing.txt` | The 2 cited papers with no full text (`0910.4379`, `1711.08013`). `M_ids_missing.txt` is empty. |
| `stats_3K.tex` | LaTeX tables: domains and grade distribution. |
| `aspect_correlation.{tex,csv}` | Spearman correlation matrix of the aspect grades. |
| `aspect/`, `aspect_ids.json` | Ranking-evaluation subset: 50 main papers (25 physics, 25 CS) and how they were sampled. |
| `aspect-extracted/` | For that subset: verbatim aspect spans of M (`extractions.jsonl`) and of their 958 references (`ref_extractions.jsonl`), embedding and BM25 similarities (`similarity__*.csv`), and the ranking table (`rank_eval.{tex,csv}`). |
| `temp-cs-1000/`, `temp-cs-1000_ids.json` | Input files of the 1,000 CS main papers added in the last grading run (already included in `json/`). |

### Record format (`json/*.jsonl`)

```json
{
  "m_id": "1704.08740", "r_id": "1603.07027",
  "domain": "Computer Science", "domain_conf": 0.9997, "field": "cs",
  "facet_score": 0.6826,
  "model": "gpt-6-luna", "prompt_version": "v1.4.3-fewshot", "run_id": "0d51e0ea-…",
  "aspects": {
    "TASK":        {"grade": "H", "value": 3, "reason": "Both predict multiple facial attributes from face images."},
    "METHOD":      {"grade": "M", "value": 2, "reason": "…"},
    "RESULT":      {"grade": "…", "value": …, "reason": "…"},
    "POSITIONING": {"grade": "NA", "value": null, "reason": "…"}
  },
  "overall": {"grade": "M", "value": 2, "reason": "…"}
}
```

- `field` is the M paper's field: `physics` (59,476 pairs), `cs` (31,125), `mixed` (1,492);
  missing on the 153 pairs from the oldest prompt version.
- `facet_score` is the original FACET relevance percentile of R for M.
- Read ids as strings (`dtype={"m_id": str, "r_id": str}` in pandas); otherwise ids such as
  `0708.2747` are parsed as numbers.

## Construction

1. **Main papers** are arXiv papers with parsed full text and bibliography, labelled by
   domain with a classifier. Up to 25 cited papers per main paper are graded.
2. **Grading.** gpt-6-luna reads the titles and abstracts of M and R and returns a grade
   and a one-sentence reason for each aspect and overall. 98.9% of pairs (91,229) use the
   final prompt `v1.4.3-fewshot`; the rest come from earlier pilot versions
   (`v1.4.2`: 694, `v1.4.1`: 170, `v1.3.1`: 153). Filter on `prompt_version` if you need a
   single prompt.
3. **Checks.** A second judge re-graded a subset to measure agreement (above).

## Limitations

- **LLM grades.** The grades come from a single LLM judge and have not yet been validated
  against human annotation. Agreement with a second LLM judge is moderate (κ_w 0.46–0.54).
- **Abstract-level only.** The judge sees titles and abstracts, so relations stated only in
  the full text are missed; this is the main reason for the many NA grades on Positioning.
- **Domain skew.** Physics and computer science make up 98.6% of the main papers.
- **Partial bibliographies.** About half of each main paper's bibliography is graded
  (median 0.50; at most 25 references per paper).
- **Small ranking subset.** Span extraction and the ranking baselines cover only 50 main
  papers so far.
