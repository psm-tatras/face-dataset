"""OpenAI Batch job for FACET: one request per (M, R) pair.

Every run gets a UUID as its run id; its folder is outputs/batches/<run_id>/.

Usage:
    python scripts/submit_batch.py create 10 --input 10K-data/facet_5K_1 --desc "5K_1, first 10" [--model gpt-6-luna] [--dry-run]
    python scripts/submit_batch.py create 100 --input 10K-data/facet_5K_1 10K-data/facet_5K_2 --desc "both, first 100"
    python scripts/submit_batch.py create --ids outputs/batches/<run_id>/failed_ids.txt --input 10K-data/facet_5K_1 --desc "rerun of <run_id>"
    python scripts/submit_batch.py download <run_id> [--watch 300]

download cancels a running batch once failures pass a threshold (tokens/quota
exhausted) and saves whatever finished; --watch keeps checking until it ends.
create --ids rebuilds only the listed pairs (failed_ids.txt / missing_ids.txt);
give it the same --input as the original run (run.json records it as "data").
--input (required; alias --data) names the folder(s) of citing-paper JSON files,
searched recursively; both archive formats are read (see load_paper).

Few-shot examples by field: --domains takes one or more {m_id: domain} files from
notebooks/qwen_domain_classification.ipynb (default: DOMAINS in .env, paths
separated by spaces; quote a path that contains one). create stops if neither is given; pass --no-domains to
grade everything with the mixed set on purpose.
Physics papers get the physics examples, CS/EESS/Statistics the CS ones, and
everything else (maths, biology, unclassified, no --domains) the mixed set.
The classifier's <name>_conf.json next to each domain file is read too: a paper
below --min-conf (default 0.8) gets the mixed set, whatever its label.
Give a rerun (--ids) the same --domains as the original run (run.json records it).

Citing papers that look like reviews, surveys, lecture notes or talks (see
review_reason) are skipped and not counted in N; run.json lists them with the
matched phrase. --keep-reviews grades them anyway.

Processed tracking: download adds every successfully graded pair to
outputs/batches/processed_ids.txt. create skips those pairs and the pairs of
submitted batches not yet downloaded; an M whose pairs are all done is skipped
and not counted in N, a partly done M sends only its missing pairs. With --ids
the listed pairs are sent even if processed (only pending ones are skipped).

Files in outputs/batches/<run_id>/:
    run.json        run id, description, model, prompt version, counts, skipped items
    pairs.jsonl     one line per request: custom_id, m_id, r_id + the file's scores
                    (cosine, bm25 in the old format; facet_score in the new one)
    requests.jsonl  the batch input uploaded to OpenAI
    batch.json      OpenAI batch object (create, then refreshed by download)
    output.jsonl    raw OpenAI output            (download)
    errors.jsonl    OpenAI error file, if any    (download)
    records.jsonl   parsed grades + those scores (download)
    failed_ids.txt  requests that errored or gave an unusable reply (download)
    missing_ids.txt requests that never ran, e.g. after a cancel   (download)
"""

import argparse
import json
import os
import re
import shlex
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils import prompts as P  # noqa: E402

load_dotenv(ROOT / ".env", override=True)

BATCH_DIR = ROOT / "outputs" / "batches"
# Every (M, R) pair graded successfully, per judging model; create skips these.
# gpt-6-luna keeps the original name; other models get processed_ids__<model>.txt,
# so a second judge grades the same pairs instead of skipping them.
PROCESSED_FILE = BATCH_DIR / "processed_ids.txt"
LEGACY_MODEL = "gpt-6-luna"
ENDED = {"completed", "failed", "expired", "cancelled"}
# Error codes meaning the account ran out of tokens / quota / budget.
TOKEN_ERRORS = {"insufficient_quota", "billing_hard_limit_reached", "token_limit_exceeded"}
DEFAULT_MODEL = os.getenv("OPENAI_MODEL") or "gpt-6-luna"
PROVIDER_MODELS = {"openai": DEFAULT_MODEL, "anthropic": "claude-haiku-5-5"}
ANTHROPIC_MAX_TOKENS = 4096    # hard cap on thinking + reply; a reply needs ~200
# Cancel a running batch only when failures pass this: a few stray failures
# (timeouts, server errors) are normal; quota exhaustion fails many quickly.
CANCEL_MIN_FAILED = 5
CANCEL_FAILED_SHARE = 0.02
# After a cancel, keep polling this long (s) so the partial results get saved.
CANCEL_WAIT = 600
CANCEL_POLL = 30


def _text(x) -> str:
    return x.strip() if isinstance(x, str) else ""


# Reviews, surveys, lectures and talks make poor citing papers: they have no
# method of their own and cite a whole area, so every reference grades M.
_REVIEW_TITLE = re.compile(
    r"\b(review|survey|overview|lectures?|lecture notes|tutorial|primer|"
    r"introduction to|status of|progress in|recent (developments|advances|progress)|"
    r"perspectives? on)\b", re.I)
_REVIEW_ANYWHERE = re.compile(
    r"\b(this|the present|our) (review|survey|overview)\b|\bin this (review|survey)\b|"
    r"\b(these|the present) (lectures|lecture notes|notes)\b|"
    r"\bthis (article|paper|chapter|contribution|report) "
    r"(reviews|surveys|summari[sz]es|gives an overview)\b|"
    r"\breview article\b|\b(invited|plenary) talk\b|\btalk (given|presented|delivered) at\b|"
    r"\bcontribution to the proceedings\b|\bto appear in the proceedings\b", re.I)
# Only in the first sentence: research papers often say "we briefly review X" later on.
_REVIEW_OPENING = re.compile(
    r"\b(we|i) (briefly )?(review|survey|summari[sz]e|give an overview|present an overview)\b", re.I)


def review_reason(title: str, abstract: str) -> str | None:
    """Why M looks like a review, survey, lecture notes or talk; None if it does not."""
    if m := _REVIEW_TITLE.search(title):
        return f"title: {m.group(0)}"
    if m := _REVIEW_ANYWHERE.search(abstract):
        return f"abstract: {m.group(0)}"
    first = re.split(r"(?<=[.!?])\s+", abstract.strip(), maxsplit=1)[0]
    if m := _REVIEW_OPENING.search(first):
        return f"first sentence: {m.group(0)}"
    return None


def load_paper(path: Path):
    """Read one citing-paper file in either archive format.

    Returns (m_id, m_title, m_abstract, refs) with refs a list of
    (r_id, title, abstract, scores), where scores holds whatever ranking
    scores the file carries:
      old (face_50_human_eval, <id>_he.json): refs[r_id] = {ref_title, ref_abstract,
          ref_cosine, ref_bm25}                    -> {"cosine", "bm25"}
      new (10K-data/facet_5K_*, <id>.json): references[r_id] = [{r_id: {title,
          abstract, facet_score: {score, ...}, ...}}] -> {"facet_score"}
    """
    d = json.loads(path.read_text())
    m_id = d.get("m_id") or path.stem.removesuffix("_he")
    refs = []
    if "references" in d:
        for r_id, wrapped in d["references"].items():
            r = wrapped[0][r_id] if isinstance(wrapped, list) else wrapped
            refs.append((r_id, _text(r.get("title")), _text(r.get("abstract")),
                         {"facet_score": (r.get("facet_score") or {}).get("score")}))
    else:
        for r_id, r in d["refs"].items():
            refs.append((r_id, _text(r.get("ref_title")), _text(r.get("ref_abstract")),
                         {"cosine": r.get("ref_cosine"), "bm25": r.get("ref_bm25")}))
    return m_id, _text(d.get("m_title")), _text(d.get("m_abstract")), refs


def processed_file(model: str) -> Path:
    """processed_ids.txt for gpt-6-luna, processed_ids__<model>.txt for any other judge."""
    if model == LEGACY_MODEL:
        return PROCESSED_FILE
    return BATCH_DIR / f"processed_ids__{re.sub(r'[^A-Za-z0-9._-]', '_', model)}.txt"


def _read_processed(model: str) -> set[str]:
    """custom_ids (m_id__r_id) this model graded successfully in any finished run."""
    f = processed_file(model)
    if not f.exists():
        return set()
    return {l.strip() for l in f.read_text().splitlines() if l.strip()}


def _add_processed(ids: list[str], model: str) -> None:
    """Merge ids into the model's processed list (kept sorted, no duplicates)."""
    all_ids = _read_processed(model) | set(ids)
    f = processed_file(model)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("".join(i + "\n" for i in sorted(all_ids)))


def _pending_ids(model: str) -> set[str]:
    """custom_ids this model has in submitted batches not yet downloaded, and in
    run_sync.py runs that have not finished (resume or finalize them)."""
    ids = set()
    for run_file in BATCH_DIR.glob("*/run.json"):
        run = json.loads(run_file.read_text())
        if run.get("model", LEGACY_MODEL) != model:
            continue
        if (run.get("openai_batch_id") or run.get("mode") == "sync") and not run.get("ended_utc"):
            pairs = run_file.parent / "pairs.jsonl"
            ids |= {json.loads(l)["custom_id"] for l in pairs.read_text().splitlines() if l.strip()}
    return ids


def _read_ids(path: str) -> dict[str, set[str]]:
    """custom_ids file (one m_id__r_id per line) -> {m_id: {r_id, ...}}."""
    want: dict[str, set[str]] = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            m_id, r_id = line.split("__", 1)
            want.setdefault(m_id, set()).add(r_id)
    return want


def _read_domains(paths: list[str]) -> tuple[dict[str, str], dict[str, float]]:
    """Merge {m_id: domain} files and their <name>_conf.json confidence files.

    A later file wins on a repeated m_id. A domain file without a conf file
    next to it gives no confidences (its papers are never treated as low-confidence).
    """
    domains: dict[str, str] = {}
    conf: dict[str, float] = {}
    for p in map(Path, paths):
        domains.update(json.loads(p.read_text()))
        conf_path = p.with_name(p.stem + "_conf.json")
        if conf_path.exists():
            conf.update(json.loads(conf_path.read_text()))
        else:
            print(f"  no {conf_path.name}: --min-conf not applied to {p.name}")
    return domains, conf


def _request_body(provider: str, model: str, field: str, reasoning_effort: str | None,
                  no_thinking: bool, messages: list[dict]) -> dict:
    """One request body. Both put the shared instructions and examples in a cached
    system prompt and the pair in the user message (see prompts.build_messages)."""
    system, user = messages
    if provider == "openai":
        body = {"model": model, "messages": messages,
                "prompt_cache_key": P.cache_key(field),   # same key per example set -> cache reuse
                "response_format": {"type": "json_object"}}
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        return body
    # anthropic: system prompt as a text block with a cache breakpoint at its end
    body = {"model": model, "max_tokens": ANTHROPIC_MAX_TOKENS,
            "system": [{"type": "text", "text": system["content"],
                        "cache_control": {"type": "ephemeral"}}],
            "messages": [user]}
    if reasoning_effort:
        body["output_config"] = {"effort": reasoning_effort}
    if no_thinking:
        body["thinking"] = _thinking_off(model, reasoning_effort)
    if model in FALLBACK_MODELS:
        # On a safety decline the API re-runs the request on a fallback model in the
        # same call (response "model" then names that model; records keep it).
        body["fallbacks"] = "default"
    return body


# Claude models whose requests carry server-side refusal fallbacks
# (beta header added by run_sync.AnthropicClient).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _thinking_off(model: str, effort: str | None) -> dict:
    """The thinking setting that turns thinking off for this model, or exit if it cannot."""
    if effort in ("xhigh", "max"):
        sys.exit(f"--no-thinking needs --reasoning-effort high or below for {model}")
    if model.startswith(("claude-opus-5-5", "claude-fable", "claude-mythos")):
        sys.exit(f"{model} cannot turn thinking off; drop --no-thinking and use "
                 f"--reasoning-effort low instead")
    if model.startswith("claude-sonnet-5-5"):
        return {"type": "between_tools"}   # Sonnet 5.5's thinking-off mode; "disabled" is a 400
    return {"type": "disabled"}


def _reply_text(body: dict) -> str:
    """The reply text of an OpenAI chat completion or an Anthropic message."""
    if "choices" in body:
        return body["choices"][0]["message"]["content"]
    return "".join(b.get("text", "") for b in body["content"] if b.get("type") == "text")


def create(n_m: int | None, desc: str, model: str, dry_run: bool = False,
           ids_file: str | None = None, data: list[str] = (),
           domain_files: list[str] | None = None, min_conf: float = 0.8,
           no_domains: bool = False, keep_reviews: bool = False,
           reasoning_effort: str | None = None, provider: str = "openai",
           no_thinking: bool = False) -> str:
    """Build one chat request per (M, R) pair and submit them.

    Either the first n_m usable papers, or exactly the pairs listed in ids_file.
    Papers come from the input folders in `data`.
    domain_files pick each paper's few-shot example set (see field_for_domain);
    a paper whose classifier confidence is below min_conf gets the mixed set.
    """
    run_id = str(uuid.uuid4())
    data = [str(Path(d).resolve()) for d in data]
    for d in data:
        if not Path(d).is_dir():
            sys.exit(f"input folder not found: {d}")
    if domain_files is None and os.getenv("DOMAINS"):
        domain_files = shlex.split(os.environ["DOMAINS"])
    if not domain_files and not no_domains:
        sys.exit("no domain files: pass --domains FILE... (or set DOMAINS in .env), "
                 "or --no-domains to give every paper the mixed examples")
    if no_domains:
        domain_files = []
    domain_files = [str(Path(p).resolve()) for p in (domain_files or [])]
    domains, confs = _read_domains(domain_files)
    if domain_files:
        print(f"domains for {len(domains)} papers from {len(domain_files)} file(s); "
              f"below confidence {min_conf} -> mixed")
    else:
        print("no --domains: every paper gets the mixed example set")
    field_of_m: dict[str, str] = {}
    low_conf_m: list[str] = []
    files = sorted((f for d in data for f in Path(d).rglob("*.json")), key=lambda f: f.name)
    if not files:
        sys.exit(f"no .json files in {data}")
    print(f"{len(files)} paper files in {', '.join(data)}")
    want = _read_ids(ids_file) if ids_file else None
    processed, pending = _read_processed(model), _pending_ids(model)
    if want is None:
        done = processed | pending
        print(f"skipping {len(processed)} pairs {model} already graded ({processed_file(model).name}) "
              f"and {len(pending)} in batches not yet downloaded")
    else:                                    # --ids is an explicit rerun: processed pairs are re-sent
        done = pending
        print(f"--ids: processed pairs are re-sent; skipping {len(pending)} in batches not yet downloaded")

    lines, pairs, used = [], [], []
    skipped = {"example_m": [], "m_no_abstract": [], "review_m": [], "r_no_abstract": [],
               "done_m": [], "partly_done_m": []}
    review_why: dict[str, str] = {}
    for f in files:
        if want is None and len(used) == n_m:
            break
        if want is not None and f.stem.removesuffix("_he") not in want:
            continue
        m_id, m_title, m_abs, refs = load_paper(f)
        if m_id in P.EXAMPLE_M_IDS:          # few-shot example papers never get graded
            skipped["example_m"].append(m_id)
            continue
        if not m_abs:
            skipped["m_no_abstract"].append(m_id)
            continue
        if not keep_reviews and (why := review_reason(m_title, m_abs)):
            skipped["review_m"].append(m_id)   # not counted in n_m
            review_why[m_id] = why
            continue
        domain, conf = domains.get(m_id), confs.get(m_id)
        low_conf = conf is not None and conf < min_conf
        field = "mixed" if low_conf else P.field_for_domain(domain)
        n_before, n_done = len(lines), 0
        for r_id, r_title, r_abs, scores in refs:
            if want is not None and r_id not in want[m_id]:
                continue
            if not r_abs:
                skipped["r_no_abstract"].append(f"{m_id}__{r_id}")
                continue
            custom_id = f"{m_id}__{r_id}"
            if custom_id in done:            # graded already, or in a batch not yet downloaded
                n_done += 1
                continue
            body = _request_body(provider, model, field, reasoning_effort, no_thinking,
                                 P.build_messages(m_title, m_abs, r_title, r_abs, field=field))
            lines.append({
                "custom_id": custom_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body,
            })
            pairs.append({"custom_id": custom_id, "m_id": m_id, "r_id": r_id,
                          "domain": domain, "domain_conf": conf, "field": field, **scores})
        if len(lines) > n_before:
            used.append(m_id)
            field_of_m[m_id] = field
            if low_conf:
                low_conf_m.append(m_id)
            if n_done:
                skipped["partly_done_m"].append(m_id)   # only its missing pairs are sent
        elif n_done:
            skipped["done_m"].append(m_id)   # every pair processed or pending: M not counted

    if want is not None:
        asked = {f"{m}__{r}" for m, rs in want.items() for r in rs}
        not_found = sorted(asked - {p["custom_id"] for p in pairs})
        if not_found:
            print(f"  {len(not_found)} listed ids not built (not in archive or skipped), "
                  f"e.g. {not_found[:3]}")

    if not lines:
        sys.exit("nothing to submit: every selected pair is processed or already in a batch")

    # OpenAI rejects a whole batch if any custom_id repeats (e.g. X.json and X_he.json).
    dupes = [cid for cid, n in Counter(l["custom_id"] for l in lines).items() if n > 1]
    if dupes:
        sys.exit(f"duplicate custom_id(s), nothing written: {dupes[:5]} ({len(dupes)} total)")

    out = BATCH_DIR / run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "requests.jsonl").write_text(
        "".join(json.dumps(l, ensure_ascii=False) + "\n" for l in lines))
    (out / "pairs.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs))
    run = {
        "run_id": run_id,
        "description": desc,
        "ids_file": ids_file,
        "data": data,
        "domain_files": domain_files,
        "fields": dict(Counter(field_of_m.values())),   # papers per example set
        "unclassified_m": [m for m in used if m not in domains],
        "min_conf": min_conf,
        "low_conf_m": low_conf_m,                       # domain known but unsure -> mixed
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "provider": provider,
        "reasoning_effort": reasoning_effort,             # None = the model's default
        "no_thinking": no_thinking,
        "prompt_version": P.PROMPT_VERSION,
        "m_ids": used,
        "n_requests": len(lines),
        "skipped": {k: v for k, v in skipped.items() if v},
        "keep_reviews": keep_reviews,
        "review_reasons": review_why,                   # m_id -> matched phrase
        "dry_run": dry_run,
    }
    print(f"run {run_id}: {len(used)} papers, {len(lines)} requests -> {out}")
    print(f"  example sets (papers): {run['fields']}")
    if domain_files and run["unclassified_m"]:
        print(f"  {len(run['unclassified_m'])} papers not in the domain file(s) -> mixed")
    if low_conf_m:
        print(f"  {len(low_conf_m)} papers below confidence {min_conf} -> mixed")
    for k, v in skipped.items():
        if v:
            print(f"  skipped {k}: {len(v)}")
    for m_id, why in list(review_why.items())[:5]:
        print(f"    review: {m_id} ({why})")

    if not dry_run:
        client = OpenAI()
        upload = client.files.create(file=(out / "requests.jsonl").open("rb"), purpose="batch")
        batch = client.batches.create(
            input_file_id=upload.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={"run_id": run_id, "description": desc[:500],
                      "prompt_version": P.PROMPT_VERSION, "model": model},
        )
        run["openai_batch_id"] = batch.id
        (out / "batch.json").write_text(batch.model_dump_json(indent=1))
        print(f"  openai batch {batch.id} ({batch.status})")
    (out / "run.json").write_text(json.dumps(run, indent=1, ensure_ascii=False))
    return run_id


def _error_code(row: dict):
    """Error code of one line of the batch error file."""
    err = row.get("error") or ((row.get("response") or {}).get("body") or {}).get("error") or {}
    return err.get("code") or err.get("type")


def download(run_id: str, watch: int = 0) -> None:
    """Check the run's batch; stop it on failures; save results once it has ended.

    While the batch runs, any failed request cancels it: every request has the
    same shape, so failures mid-run mean an account problem (tokens/quota
    exhausted) and the rest would fail too. With watch > 0, re-check every
    `watch` seconds until the batch ends.
    """
    out = BATCH_DIR / run_id
    run = json.loads((out / "run.json").read_text())
    if "openai_batch_id" not in run:
        sys.exit(f"run {run_id} has no OpenAI batch (dry run?)")

    client = OpenAI()
    cancel_deadline = None
    while True:
        batch = client.batches.retrieve(run["openai_batch_id"])
        c = batch.request_counts
        print(f"run {run_id} [{run['description']}]: {batch.status} "
              f"({c.completed}/{c.total} done, {c.failed} failed)")
        (out / "batch.json").write_text(batch.model_dump_json(indent=1))

        limit = max(CANCEL_MIN_FAILED, CANCEL_FAILED_SHARE * (c.total or 0))
        if batch.status == "in_progress" and c.failed >= limit:
            client.batches.cancel(batch.id)
            cancel_deadline = time.time() + CANCEL_WAIT
            print(f"  {c.failed} failed (limit {limit:.0f}; tokens/quota exhausted?) -> "
                  f"batch cancelled; waiting up to {CANCEL_WAIT}s to save finished results")
        if batch.status in ENDED:
            break
        if batch.status == "cancelling" and cancel_deadline is None:
            cancel_deadline = time.time() + CANCEL_WAIT   # cancelled earlier or elsewhere
        if cancel_deadline is not None:
            if time.time() > cancel_deadline:
                print("  still cancelling; run download again later to save results")
                break
            time.sleep(CANCEL_POLL)
            continue
        if not watch:
            break
        time.sleep(watch)

    def mark_ended():
        """Record the end, so create stops treating this run's pairs as pending."""
        run["ended_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        run["final_status"] = batch.status
        (out / "run.json").write_text(json.dumps(run, indent=1, ensure_ascii=False))

    if batch.status == "failed":                 # rejected as a whole, e.g. token_limit_exceeded
        for e in (batch.errors.data if batch.errors else []):
            print(f"  batch error {e.code}: {e.message}")
        mark_ended()
        return
    if batch.status not in ENDED:
        return

    failed, n_err = [], 0
    if batch.error_file_id:
        err_text = client.files.content(batch.error_file_id).text
        (out / "errors.jsonl").write_text(err_text)
        rows = [json.loads(l) for l in err_text.splitlines() if l.strip()]
        failed += [r["custom_id"] for r in rows]
        n_err = len(rows)
        codes = Counter(_error_code(r) for r in rows)
        print(f"  {len(rows)} requests failed: {dict(codes)}")
        if codes.keys() & TOKEN_ERRORS:
            print("  -> tokens/quota exhausted: top up, then re-run the ids in failed_ids.txt")
    if not batch.output_file_id:
        if failed:
            (out / "failed_ids.txt").write_text("\n".join(failed) + "\n")
        all_ids = [json.loads(l)["custom_id"] for l in (out / "pairs.jsonl").read_text().splitlines()]
        missing = [cid for cid in all_ids if cid not in set(failed)]
        (out / "missing_ids.txt").write_text("".join(cid + "\n" for cid in missing))
        print(f"no output file (no request finished); see errors.jsonl; "
              f"{len(missing)} never ran -> missing_ids.txt")
        mark_ended()
        return
    raw = client.files.content(batch.output_file_id).text
    (out / "output.jsonl").write_text(raw)
    save_results(out, run, raw, failed, batch.status)


def save_results(out: Path, run: dict, raw: str, failed: list[str], status: str) -> None:
    """Turn a run's raw output (batch output format) into records.jsonl and finish the run.

    raw: output.jsonl text, one {"custom_id", "response": {"body": chat completion}}
    per line; failed: custom_ids that errored. Writes records.jsonl,
    failed_ids.txt and missing_ids.txt, adds the graded pairs to
    processed_ids.txt and marks the run ended. Shared by download and run_sync.py.
    """
    run_id = run["run_id"]
    meta = {}
    for line in (out / "pairs.jsonl").read_text().splitlines():
        p = json.loads(line)
        meta[p["custom_id"]] = p

    ok_ids = []
    with open(out / "records.jsonl", "w") as f:
        for line in raw.splitlines():
            row = json.loads(line)
            cid = row["custom_id"]
            p = meta.get(cid, {})
            rec = {"run_id": run_id, "m_id": p.get("m_id"), "r_id": p.get("r_id"),
                   **{k: v for k, v in p.items() if k not in ("custom_id", "m_id", "r_id")},
                   "prompt_version": run["prompt_version"]}
            try:
                body = row["response"]["body"]
                rec["model"] = body["model"]
                parsed = P.parse_reply(_reply_text(body))
                rec["aspects"] = {a: parsed[a] for a in P.ASPECTS}
                rec["overall"] = parsed["OVERALL"]
                ok_ids.append(cid)
            except (KeyError, TypeError, IndexError, ValueError) as e:
                rec["error"] = f"{type(e).__name__}: {e}"
                failed.append(cid)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if failed:
        (out / "failed_ids.txt").write_text("\n".join(failed) + "\n")
    seen = {json.loads(l)["custom_id"] for l in raw.splitlines() if l.strip()} | set(failed)
    missing = [cid for cid in meta if cid not in seen]
    (out / "missing_ids.txt").write_text("".join(cid + "\n" for cid in missing))
    print(f"{len(ok_ids)} parsed, {len(failed)} failed/unusable -> {out / 'records.jsonl'}")
    if missing:
        print(f"  {len(missing)} requests never ran (run {status}) -> missing_ids.txt")
    _add_processed(ok_ids, run.get("model", LEGACY_MODEL))
    run["ended_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    run["final_status"] = status
    (out / "run.json").write_text(json.dumps(run, indent=1, ensure_ascii=False))
    print(f"  {len(ok_ids)} pairs added to {processed_file(run.get('model', LEGACY_MODEL))} "
          f"(failed/missing ones stay unprocessed, so the next create picks them up)")


def add_create_args(a: argparse.ArgumentParser) -> None:
    """Options of `create`, shared with run_sync.py."""
    a.add_argument("n_m", type=int, nargs="?", help="number of citing papers (first N usable, by file name)")
    a.add_argument("--ids", metavar="FILE", help="only these m_id__r_id pairs (e.g. failed_ids.txt)")
    a.add_argument("-i", "--input", "--data", dest="data", nargs="+", metavar="DIR", required=True,
                   help="input folder(s) of citing-paper JSON files, e.g. 10K-data/facet_5K_1")
    dom = a.add_mutually_exclusive_group()
    dom.add_argument("--domains", nargs="+", metavar="FILE",
                     help="{m_id: domain} file(s) from the Qwen classifier; picks the "
                          "few-shot examples per paper (default: DOMAINS in .env; "
                          "required unless --no-domains)")
    dom.add_argument("--no-domains", action="store_true",
                     help="no domain files: every paper gets the mixed examples "
                          "(also ignores DOMAINS in .env)")
    a.add_argument("--min-conf", type=float, default=0.8, metavar="P",
                   help="papers whose domain confidence (<domains>_conf.json) is below P "
                        "get the mixed examples (default 0.8; 0 disables)")
    a.add_argument("--desc", required=True, help="short description of this run")
    a.add_argument("--model", default=None,
                   help=f"judging model (default: {PROVIDER_MODELS['openai']} for openai, "
                        f"{PROVIDER_MODELS['anthropic']} for anthropic)")
    a.add_argument("--keep-reviews", action="store_true",
                   help="also grade citing papers that look like reviews, surveys, lectures or talks")
    a.add_argument("--reasoning-effort", metavar="LEVEL",
                   help="reasoning effort sent with each request (e.g. minimal, low); "
                        "default: the model's own. Lower = fewer output tokens, may change grades")


def create_from_args(ap: argparse.ArgumentParser, args, dry_run: bool) -> str:
    if (args.n_m is None) == (args.ids is None):
        ap.error("create needs either n_m or --ids, not both")
    provider = getattr(args, "provider", "openai")
    model = args.model or PROVIDER_MODELS[provider]
    return create(args.n_m, args.desc, model, dry_run, args.ids, args.data,
                  args.domains, args.min_conf, args.no_domains, args.keep_reviews,
                  args.reasoning_effort, provider, getattr(args, "no_thinking", False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("create", help="build and submit a batch")
    add_create_args(a)
    a.add_argument("--dry-run", action="store_true", help="write the files, do not upload")
    b = sub.add_parser("download", help="download results if the batch is complete")
    b.add_argument("run_id")
    b.add_argument("--watch", type=int, default=0, metavar="SEC",
                   help="re-check every SEC seconds until the batch ends")
    args = ap.parse_args()

    if args.cmd == "create":
        create_from_args(ap, args, args.dry_run)
    else:
        download(args.run_id, args.watch)
