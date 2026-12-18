# FACET dataset: aspect-level grades for citations

FACET grades how a cited paper **R** relates to a citing paper **M**, aspect by aspect,
from the two titles and abstracts. An LLM judge (gpt-6-luna by default) gives every
M→R pair a grade on four aspects and an overall grade:

| Aspect | Question |
|---|---|
| `TASK` | How does R bear on the specific problem M sets out to solve? |
| `METHOD` | How does R bear on M's approach (model, algorithm, technique, resource)? |
| `RESULT` | How do R's findings bear on what M reports finding? |
| `POSITIONING` | Does R state the gap or limitation M addresses, or what M positions itself against? |
| `OVERALL` | How relevant is R to M as a whole? |

Grades: `E` essential (4), `H` high (3), `M` medium (2), `L` low (1), `N` unrelated (0),
`NA` the aspect is not stated in M's or R's abstract. Full definitions and the decision
rules the judge follows are in [docs/aspect-definitions.md](docs/aspect-definitions.md);
the prompts themselves are in [utils/prompts.py](utils/prompts.py).

The repository also holds the tools to check grade quality (agreement between two
judges), extract aspect spans from abstracts, and evaluate retrieval baselines against
the grades.

## Setup

Python 3.12. Install the packages the scripts import:

```bash
pip install openai anthropic python-dotenv numpy pandas torch transformers
```

`torch` and `transformers` are needed only for `aspect_similarity.py`; a GPU makes it
much faster. The embedding models (SciNCL, SciBERT, SPECTER2) are downloaded from
Hugging Face on first use.

Create a `.env` file in the repository root (it is git-ignored; never commit it):

```bash
OPENAI_API_KEY=...         # grading and extraction with gpt-6-luna
OPENAI_MODEL=gpt-6-luna    # optional, default judge
ANTHROPIC_API_KEY=...      # optional: Claude as a second judge
DOMAINS="10K-data/qwen_domains_5K_1.json 10K-data/qwen_domains_5K_2.json"  # optional default for --domains
M_ARCHIVE=...              # optional: folder of the older face_50_human_eval files
DEEPSEEK_API_KEY=...       # notebook only
DEEPSEEK_BASE_URL=...      # notebook only
DEEPSEEK_MODEL=...         # notebook only
```

## Data

Data files are not in git (`*.json`, `*.jsonl` and `*.csv` are ignored); keep them
alongside the code in these folders.

| Folder | Contents |
|---|---|
| `10K-data/facet_5K_1/`, `facet_5K_2/` | One JSON file per citing paper: `m_id`, `m_title`, `m_abstract` and up to 25 `references`, each with title, abstract, citation contexts and FACET scores. |
| `10K-data/qwen_domains_5K_*.json` | `{m_id: domain}` labels from the Qwen classifier ([notebooks/qwen_domain_classification.ipynb](notebooks/qwen_domain_classification.ipynb)); `*_conf.json` holds the confidences. |
| `10K-data/kappa-test-set/` | 1,000 papers (500 physics, 500 CS) graded by two judges for agreement. |
| `3K-data/json/` | The released grades: every gpt-6-luna `records.jsonl`, one file per run (`<run>__<prompt version>__records.jsonl`). Currently 4,546 papers and 92,246 pairs. |
| `3K-data/aspect/`, `3K-data/aspect-extracted/` | 50 papers (25 physics, 25 CS) with extracted aspect spans for them and their references, plus baseline similarities and the ranking evaluation. |
| `outputs/batches/<run_id>/` | One folder per grading run (see below). |
| `outputs/extractions/` | Processed-ID lists for extraction. |

## Pipeline

Every script prints its full usage with `-h`. The VS Code run configurations in
`.vscode/launch.json` cover the common commands (`Batch: …`, `Sync: …`, `Kappa: …`).

### 1. Grade M→R pairs

Two ways to send the same requests; both write the same run folder.

```bash
# Synchronous API: hours, about 2x the batch price per uncached token
python scripts/run_sync.py create 1000 -i 10K-data/facet_5K_2 \
    --domains 10K-data/qwen_domains_5K_2.json --reasoning-effort low --desc "1000 CS papers"
python scripts/run_sync.py resume <run_id>       # after Ctrl-C or a crash

# OpenAI Batch API: cheaper, up to a day
python scripts/submit_batch.py create 1000 -i 10K-data/facet_5K_2 \
    --domains 10K-data/qwen_domains_5K_2.json --reasoning-effort low --desc "1000 CS papers"
python scripts/submit_batch.py download <run_id> --watch 300
```

- `N` is the number of citing papers; their references are all graded.
- `--domains` picks the few-shot examples per paper: physics papers get physics examples,
  CS/EESS/statistics the CS ones, everything else (or confidence below `--min-conf`, default
  0.8) a mixed set. It is required unless `--no-domains` is given.
- Reviews, surveys and lecture notes are skipped unless `--keep-reviews` is given.
- `--dry-run` builds the requests and stops, to check counts before spending anything.
- `run_sync.py --provider anthropic` grades with Claude (default Haiku 5.5) as a second judge.

**Run folder** `outputs/batches/<run_id>/`: `run.json` (settings and counts),
`pairs.jsonl`, `requests.jsonl`, `output.jsonl` (raw replies), `records.jsonl` (parsed
grades, one line per pair), `errors.jsonl`, `failed_ids.txt`, `missing_ids.txt`.

**Processed pairs.** Every pair graded successfully is added to
`outputs/batches/processed_ids.txt` (`processed_ids__<model>.txt` for other judges).
`create` skips those pairs and those of runs still in progress, so nothing is graded
twice. To re-grade specific pairs, pass them with `--ids FILE` (for example a run's
`failed_ids.txt`).

To add a finished run to the release, copy its `records.jsonl` into `3K-data/json/`
under the same naming scheme.

### 2. Check agreement between judges

```bash
python scripts/kappa.py outputs/batches/<run A> outputs/batches/<run B> --by field --confusion POSITIONING
```

Reports per aspect the exact agreement, Cohen's kappa and linear-weighted kappa, NA
agreement, a per-field breakdown and a confusion matrix. A folder of DeepSeek
ground-truth files (`*_gt.json`) can be given as either judge; grades are then mapped
to its three levels.

### 3. Extract aspect spans

```bash
python scripts/extract.py 3K-data/aspect --refs --reasoning-effort low --out 3K-data/aspect-extracted
```

Copies, verbatim, the spans of each abstract that state its task, method, result and
positioning (prompt `x1.0-extractive`). `--refs` also extracts each distinct reference
once. Spans that are not exact substrings of the abstract are kept under `rejected`,
never repaired. Writes `extractions.jsonl` (M papers) and `ref_extractions.jsonl`
(references); finished papers are listed in `outputs/extractions/processed_*ids__*.txt`
and skipped next time. Re-running the same command resumes.

### 4. Baseline similarities

```bash
python scripts/aspect_similarity.py 3K-data/aspect-extracted --papers 3K-data/aspect                     # SciNCL
python scripts/aspect_similarity.py 3K-data/aspect-extracted --papers 3K-data/aspect --model allenai/specter2
python scripts/aspect_similarity.py 3K-data/aspect-extracted --papers 3K-data/aspect --model allenai/scibert_scivocab_uncased
```

For every M→R pair: per aspect, the embedding cosine and BM25 score of the extracted
spans (`<aspect>_sim`, `<aspect>_bm25`), and the same on title + abstract
(`title_abstract_sim`, `title_abstract_bm25`). Writes `similarity__<model>.csv`. SPECTER2
is applied with its proximity adapter, built in (no `adapters` library needed).
Read the CSVs with `dtype={"m_id": str, "r_id": str}`, or IDs such as `0708.2747`
lose their leading zero.

### 5. Ranking evaluation

```bash
D=3K-data/aspect-extracted
python scripts/rank_eval.py --grades 3K-data/json \
    --sim $D/similarity__scincl.csv $D/similarity__scibert_scivocab_uncased.csv $D/similarity__specter2.csv \
    --out $D/rank_eval
```

Ranks each paper's references by every baseline and compares with the gold grades:
pairwise accuracy per aspect, and an aggregate (the four aspects pooled) with pairwise
accuracy, Kendall's τ_b and nDCG, macro-averaged over papers. *Family 1* uses the
extracted spans, *Family 2* title + abstract. Writes a LaTeX table (`.tex`) and all
numbers (`.csv`).

### 6. Dataset statistics

```bash
python scripts/dataset_stats.py 3K-data/json --out 3K-data/stats_3K.tex
```

Two LaTeX tables: papers by domain (references per paper, share of each bibliography
that is graded) and the grade distribution per aspect.

## Notebooks

- [notebooks/prototype.ipynb](notebooks/prototype.ipynb): grade a few pairs interactively
  (DeepSeek or OpenAI), to try out prompt changes.
- [notebooks/qwen_domain_classification.ipynb](notebooks/qwen_domain_classification.ipynb):
  produces the `qwen_domains_*.json` domain labels used by `--domains`.

## Changing the prompt

Edit [utils/prompts.py](utils/prompts.py) and bump `PROMPT_VERSION` (grading) or
`EXTRACT_PROMPT_VERSION` (extraction). Every record stores the prompt version it was
graded with, so results from different versions can be told apart; for extraction, a new
version starts a new processed list. Keep [docs/aspect-definitions.md](docs/aspect-definitions.md)
in step with the prompt.
