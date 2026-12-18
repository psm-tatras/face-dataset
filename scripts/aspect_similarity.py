"""Per-aspect similarity of every M->R pair, from extracted aspect spans:
embedding cosine (SciNCL by default, SciBERT etc. via --model) and BM25.

Input: an extraction folder written by extract.py --refs
    extractions.jsonl      M papers: m_id, file, aspects {aspect: [{text, start, end}]}
    ref_extractions.jsonl  references: r_id, cited_by [m_id], abstract, aspects
Pairs are every (m_id, r_id) with r_id cited by an extracted M paper.

For each aspect A (TASK, METHOD, RESULT, POSITIONING) the aspect text of a paper
is its spans for A joined in abstract order. Per pair:
    A_sim    cosine of the embeddings of M's and R's A text
    A_bm25   BM25 Okapi score of R's A text for the query M's A text
Both are empty (NaN) when either paper has no span for A. Also, when --papers
gives the folder of M files (for the M titles and abstracts):
    title_abstract_sim, title_abstract_bm25   the same on "title [SEP] abstract"
                                              (BM25: title + abstract), a baseline

BM25: one corpus per aspect (and one for title+abstract) made of the distinct R texts
of that aspect, so IDF and average length come from the reference side.
Tokens: lower-cased words (\\w+), English stopwords removed, no stemming;
k1=1.5, b=0.75. Scores are raw (not comparable across aspects or M papers);
normalise per M later if needed.

Embeddings: [CLS] pooling for SciNCL/SPECTER-style models (how they are
trained), mean pooling otherwise (e.g. SciBERT); --pooling overrides.
SPECTER2 (--model allenai/specter2) is allenai/specter2_base plus its proximity
adapter [PRX], applied here directly (bottleneck after each layer's feed-forward
output, as the adapters library does for this config), so the adapters library
is not needed.
Texts are cut at 512 tokens.

Usage:
    python scripts/aspect_similarity.py 3K-data/aspect-extracted --papers 3K-data/aspect
    python scripts/aspect_similarity.py 3K-data/aspect-extracted --papers 3K-data/aspect \\
        --model allenai/scibert_scivocab_uncased
Output (default): <folder>/similarity__<model name>.csv, one row per pair.
"""

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import submit_batch as SB  # noqa: E402  (paper reader)

ASPECTS = ["TASK", "METHOD", "RESULT", "POSITIONING"]
DEFAULT_MODEL = "malteos/scincl"
CLS_MODELS = ("scincl", "specter")         # trained with [CLS] pooling
STOPWORDS = set("""a about above after again against all am an and any are as at be because
been before being below between both but by can could did do does doing down during each
few for from further had has have having he her here hers herself him himself his how i if
in into is it its itself just me more most my myself no nor not now of off on once only or
other our ours ourselves out over own same she should so some such than that the their
theirs them themselves then there these they this those through to too under until up very
was we were what when where which while who whom why will with would you your yours
yourself yourselves also we our us via using based""".split())


# ---------------------------------------------------------------- inputs

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"no {path}")
    return [json.loads(l) for l in path.open() if l.strip()]


def aspect_text(row: dict, aspect: str) -> str:
    spans = sorted(row["aspects"].get(aspect) or [], key=lambda s: s["start"])
    return " ".join(" ".join(s["text"].split()) for s in spans)


def ta_text(title: str | None, abstract: str | None) -> str:
    title, abstract = " ".join((title or "").split()), " ".join((abstract or "").split())
    return f"{title} [SEP] {abstract}" if title and abstract else (title or abstract)


def load(folder: Path, papers: Path | None):
    """-> pairs [(m_id, r_id)], texts {(kind, id): {aspect or 'TA': text}}
    TA (title + abstract) is "title [SEP] abstract": the form SciNCL/SPECTER are
    trained on; BERT tokenizers read the literal [SEP] as the separator token."""
    m_rows = read_jsonl(folder / "extractions.jsonl")
    r_rows = read_jsonl(folder / "ref_extractions.jsonl")
    texts = {}
    for row in m_rows:
        t = {a: aspect_text(row, a) for a in ASPECTS}
        if papers:
            _, title, abstract, _ = SB.load_paper(papers / row["file"])
            t["TA"] = ta_text(title, abstract)
        texts[("M", row["m_id"])] = t
    for row in r_rows:
        t = {a: aspect_text(row, a) for a in ASPECTS}
        t["TA"] = ta_text(row.get("title"), row.get("abstract"))
        texts[("R", row["r_id"])] = t
    pairs = sorted({(m, row["r_id"]) for row in r_rows for m in row["cited_by"]
                    if ("M", m) in texts})
    n_missing = 0
    if papers:     # references of extracted M papers that have no ref extraction
        for row in m_rows:
            for r_id, *_ in SB.load_paper(papers / row["file"])[3]:
                n_missing += ("R", r_id) not in texts
    return pairs, texts, n_missing


# ---------------------------------------------------------------- BM25

def tokens(text: str) -> list[str]:
    text = text.replace("[SEP]", " ")
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


class BM25:
    """BM25 Okapi over a fixed corpus of documents (id -> text)."""

    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = {i: Counter(tokens(t)) for i, t in docs.items() if t}
        self.len = {i: sum(c.values()) for i, c in self.tf.items()}
        self.avgdl = (sum(self.len.values()) / len(self.len)) if self.len else 0
        df = Counter(w for c in self.tf.values() for w in c)
        n = len(self.tf)
        # BM25+-style floor at 0 so very common words never subtract
        self.idf = {w: max(0.0, math.log((n - d + 0.5) / (d + 0.5) + 1)) for w, d in df.items()}

    def score(self, query: str, doc_id: str) -> float:
        tf = self.tf.get(doc_id)
        if not tf:
            return math.nan
        q = tokens(query)
        if not q:
            return math.nan
        norm = self.k1 * (1 - self.b + self.b * self.len[doc_id] / self.avgdl)
        s = 0.0
        for w in q:                       # repeated query words count again, as usual
            f = tf.get(w)
            if f:
                s += self.idf.get(w, 0.0) * f * (self.k1 + 1) / (f + norm)
        return s


# ---------------------------------------------------------------- embeddings

ADAPTER_MODELS = {"allenai/specter2": "allenai/specter2_base"}   # adapter repo -> base model


def add_bottleneck_adapter(model, adapter_repo: str) -> None:
    """Load a Pfeiffer-style bottleneck adapter (adapters-library checkpoint) into a
    BERT model in place. Per layer, with h = dense(ffn), x = attention output, LN the
    layer's own LayerNorm:  out = LN(up(relu(down(LN(h + x)))) + h + x)
    (config original_ln_before, residual_before_ln, original_ln_after, as SPECTER2's)."""
    from huggingface_hub import hf_hub_download
    cfg = json.loads(Path(hf_hub_download(adapter_repo, "adapter_config.json")).read_text())
    c = cfg["config"]
    expected = {"original_ln_before": True, "original_ln_after": True, "residual_before_ln": True,
                "mh_adapter": False, "output_adapter": True, "non_linearity": "relu",
                "ln_before": False, "ln_after": False, "is_parallel": False}
    wrong = {k: c.get(k) for k, v in expected.items() if c.get(k) != v}
    if wrong or c.get("scaling", 1.0) != 1.0:
        sys.exit(f"{adapter_repo}: unsupported adapter config {wrong}")
    sd = torch.load(hf_hub_download(adapter_repo, "pytorch_adapter.bin"), map_location="cpu",
                    weights_only=True)
    name = cfg["name"]
    for i, layer in enumerate(model.encoder.layer):
        pre = f"bert.encoder.layer.{i}.output.adapters.{name}."
        hidden = sd[pre + "adapter_down.0.weight"].shape[0]
        down = torch.nn.Linear(model.config.hidden_size, hidden)
        up = torch.nn.Linear(hidden, model.config.hidden_size)
        down.weight.data, down.bias.data = sd[pre + "adapter_down.0.weight"], sd[pre + "adapter_down.0.bias"]
        up.weight.data, up.bias.data = sd[pre + "adapter_up.weight"], sd[pre + "adapter_up.bias"]
        out = layer.output
        out.adapter_down, out.adapter_up = down, up

        def forward(hidden_states, input_tensor, out=out):
            h = out.dropout(out.dense(hidden_states))
            a = out.adapter_up(torch.relu(out.adapter_down(out.LayerNorm(h + input_tensor))))
            return out.LayerNorm(a + h + input_tensor)
        out.forward = forward
    print(f"  added adapter {name} of {adapter_repo} to {len(model.encoder.layer)} layers")


@torch.no_grad()
def embed(texts: list[str], model_name: str, pooling: str, batch: int, device: str) -> np.ndarray:
    base = ADAPTER_MODELS.get(model_name, model_name)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModel.from_pretrained(base)
    if model_name in ADAPTER_MODELS:
        add_bottleneck_adapter(model, model_name)
    model = model.to(device).eval()
    if device == "cuda":
        model = model.half()
    out = []
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # less padding
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=512,
                  return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state
        if pooling == "cls":
            v = h[:, 0]
        else:
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp(min=1)
        v = torch.nn.functional.normalize(v.float(), dim=-1)
        out.append((idx, v.cpu().numpy()))
        print(f"\r  embedded {min(s + batch, len(order))}/{len(order)}", end="", flush=True)
    print()
    vecs = np.zeros((len(texts), out[0][1].shape[1]), dtype=np.float32)
    for idx, v in out:
        vecs[idx] = v
    return vecs


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path, help="extraction folder (extract.py --refs output)")
    ap.add_argument("--papers", type=Path,
                    help="folder of the M json files (adds title_abstract_sim/_bm25)")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help=f"Hugging Face model (default {DEFAULT_MODEL}; "
                         "e.g. allenai/scibert_scivocab_uncased)")
    ap.add_argument("--pooling", choices=["auto", "cls", "mean"], default="auto",
                    help="auto: cls for SciNCL/SPECTER, mean otherwise")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, help="CSV path (default <folder>/similarity__<model>.csv)")
    args = ap.parse_args()

    pooling = args.pooling
    if pooling == "auto":
        pooling = "cls" if any(k in args.model.lower() for k in CLS_MODELS) else "mean"
    pairs, texts, n_missing = load(args.folder, args.papers)
    fields = ASPECTS + (["TA"] if args.papers else [])
    n_m = len({m for m, _ in pairs})
    print(f"{len(pairs)} pairs from {n_m} M papers and "
          f"{sum(k == 'R' for k, _ in texts)} references; model {args.model} "
          f"({pooling} pooling) on {args.device}")
    if n_missing:
        print(f"  note: {n_missing} references of these M papers have no extraction "
              "(run extract.py --refs); they are not in the output")

    # embed every distinct non-empty text once
    uniq = sorted({t for v in texts.values() for f in fields if (t := v.get(f))})
    vecs = embed(uniq, args.model, pooling, args.batch, args.device)
    pos = {t: i for i, t in enumerate(uniq)}

    bm25 = {f: BM25({r: v.get(f, "") for (k, r), v in texts.items() if k == "R"}) for f in fields}

    rows = []
    for m, r in pairs:
        tm, tr = texts[("M", m)], texts[("R", r)]
        row = {"m_id": m, "r_id": r}
        for f in fields:
            a, b = tm.get(f, ""), tr.get(f, "")
            name = "title_abstract" if f == "TA" else f.lower()
            row[f"{name}_sim"] = float(vecs[pos[a]] @ vecs[pos[b]]) if a and b else math.nan
            row[f"{name}_bm25"] = bm25[f].score(a, r) if a and b else math.nan
        rows.append(row)
    df = pd.DataFrame(rows)

    out = args.out or args.folder / f"similarity__{args.model.split('/')[-1]}.csv"
    df.to_csv(out, index=False, float_format="%.6f")
    print(f"wrote {out}: {len(df)} rows")
    print(df.drop(columns=["m_id", "r_id"]).describe().loc[["count", "mean", "50%", "max"]]
          .round(3).to_string())


if __name__ == "__main__":
    main()
