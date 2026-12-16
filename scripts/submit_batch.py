"""OpenAI Batch job for FACET: one request per (M, R) pair.

Every run gets a UUID as its run id; its folder is outputs/batches/<run_id>/.

Usage:
    python scripts/submit_batch.py create 10 --desc "Luna v1.3.1, first 10 papers" [--model gpt-6-luna] [--dry-run]
    python scripts/submit_batch.py create 100 --data 10K-data/facet_5K_1 --desc "5K_1, first 100"
    python scripts/submit_batch.py create --ids outputs/batches/<run_id>/failed_ids.txt --desc "rerun of <run_id>"
    python scripts/submit_batch.py download <run_id> [--watch 300]

download cancels a running batch once failures pass a threshold (tokens/quota
exhausted) and saves whatever finished; --watch keeps checking until it ends.
create --ids rebuilds only the listed pairs (failed_ids.txt / missing_ids.txt);
give it the same --data as the original run (run.json records it).
--data reads both archive formats (see load_paper); default is M_ARCHIVE.

Few-shot examples by field: --domains takes one or more {m_id: domain} files from
notebooks/qwen_domain_classification.ipynb (default: DOMAINS in .env, if set).
Physics papers get the physics examples, CS/EESS/Statistics the CS ones, and
everything else (maths, biology, unclassified, no --domains) the mixed set.
Give a rerun (--ids) the same --domains as the original run (run.json records it).

Processed tracking: download adds every successfully graded pair to
outputs/batches/processed_ids.txt. create skips those pairs and the pairs of
submitted batches not yet downloaded; an M whose pairs are all done is skipped
and not counted in N, a partly done M sends only its missing pairs.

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
# Every (M, R) pair graded successfully in a downloaded run; create skips these.
PROCESSED_FILE = BATCH_DIR / "processed_ids.txt"
ENDED = {"completed", "failed", "expired", "cancelled"}
# Error codes meaning the account ran out of tokens / quota / budget.
TOKEN_ERRORS = {"insufficient_quota", "billing_hard_limit_reached", "token_limit_exceeded"}
DEFAULT_MODEL = os.getenv("OPENAI_MODEL") or "gpt-6-luna"
# Cancel a running batch only when failures pass this: a few stray failures
# (timeouts, server errors) are normal; quota exhaustion fails many quickly.
CANCEL_MIN_FAILED = 5
CANCEL_FAILED_SHARE = 0.02
# After a cancel, keep polling this long (s) so the partial results get saved.
CANCEL_WAIT = 600
CANCEL_POLL = 30


def _text(x) -> str:
    return x.strip() if isinstance(x, str) else ""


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


def _read_processed() -> set[str]:
    """custom_ids (m_id__r_id) graded successfully in any downloaded run."""
    if not PROCESSED_FILE.exists():
        return set()
    return {l.strip() for l in PROCESSED_FILE.read_text().splitlines() if l.strip()}


def _add_processed(ids: list[str]) -> None:
    """Merge ids into the processed list (kept sorted, no duplicates)."""
    all_ids = _read_processed() | set(ids)
    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_FILE.write_text("".join(i + "\n" for i in sorted(all_ids)))


def _pending_ids() -> set[str]:
    """custom_ids in submitted batches whose results were not downloaded yet."""
    ids = set()
    for run_file in BATCH_DIR.glob("*/run.json"):
        run = json.loads(run_file.read_text())
        if run.get("openai_batch_id") and not run.get("ended_utc"):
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


def _read_domains(paths: list[str]) -> dict[str, str]:
    """Merge {m_id: domain} files; a later file wins on a repeated m_id."""
    domains: dict[str, str] = {}
    for p in paths:
        domains.update(json.loads(Path(p).read_text()))
    return domains


def create(n_m: int | None, desc: str, model: str, dry_run: bool = False,
           ids_file: str | None = None, data: list[str] | None = None,
           domain_files: list[str] | None = None) -> None:
    """Build one chat request per (M, R) pair and submit them.

    Either the first n_m usable papers, or exactly the pairs listed in ids_file.
    Papers come from the folders in `data` (default: M_ARCHIVE from .env).
    domain_files pick each paper's few-shot example set (see field_for_domain).
    """
    run_id = str(uuid.uuid4())
    data = [str(Path(d).resolve()) for d in (data or [os.environ["M_ARCHIVE"]])]
    if domain_files is None and os.getenv("DOMAINS"):
        domain_files = [os.environ["DOMAINS"]]
    domain_files = [str(Path(p).resolve()) for p in (domain_files or [])]
    domains = _read_domains(domain_files)
    if domain_files:
        print(f"domains for {len(domains)} papers from {len(domain_files)} file(s)")
    else:
        print("no --domains: every paper gets the mixed example set")
    field_of_m: dict[str, str] = {}
    files = sorted((f for d in data for f in Path(d).rglob("*.json")), key=lambda f: f.name)
    want = _read_ids(ids_file) if ids_file else None
    processed, pending = _read_processed(), _pending_ids()
    done = processed | pending
    print(f"skipping {len(processed)} processed pairs ({PROCESSED_FILE.name}) "
          f"and {len(pending)} in batches not yet downloaded")

    lines, pairs, used = [], [], []
    skipped = {"example_m": [], "m_no_abstract": [], "r_no_abstract": [],
               "done_m": [], "partly_done_m": []}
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
        domain = domains.get(m_id)
        field = P.field_for_domain(domain)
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
            prompt = P.build_prompt(m_title, m_abs, r_title, r_abs, field=field)
            lines.append({
                "custom_id": custom_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model,
                    "messages": [{"role": "system", "content": P.SYSTEM_PROMPT},
                                 {"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                },
            })
            pairs.append({"custom_id": custom_id, "m_id": m_id, "r_id": r_id,
                          "domain": domain, "field": field, **scores})
        if len(lines) > n_before:
            used.append(m_id)
            field_of_m[m_id] = field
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
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "prompt_version": P.PROMPT_VERSION,
        "m_ids": used,
        "n_requests": len(lines),
        "skipped": {k: v for k, v in skipped.items() if v},
        "dry_run": dry_run,
    }
    print(f"run {run_id}: {len(used)} papers, {len(lines)} requests -> {out}")
    print(f"  example sets (papers): {run['fields']}")
    if domain_files and run["unclassified_m"]:
        print(f"  {len(run['unclassified_m'])} papers not in the domain file(s) -> mixed")
    for k, v in skipped.items():
        if v:
            print(f"  skipped {k}: {len(v)}")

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
                parsed = P.parse_reply(body["choices"][0]["message"]["content"])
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
        print(f"  {len(missing)} requests never ran (batch {batch.status}) -> missing_ids.txt")
    _add_processed(ok_ids)
    mark_ended()
    print(f"  {len(ok_ids)} pairs added to {PROCESSED_FILE} "
          f"(failed/missing ones stay unprocessed, so the next create picks them up)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("create", help="build and submit a batch")
    a.add_argument("n_m", type=int, nargs="?", help="number of citing papers (first N usable, by file name)")
    a.add_argument("--ids", metavar="FILE", help="only these m_id__r_id pairs (e.g. failed_ids.txt)")
    a.add_argument("--data", nargs="+", metavar="DIR",
                   help="folder(s) of citing-paper JSON files (default: M_ARCHIVE in .env)")
    a.add_argument("--domains", nargs="+", metavar="FILE",
                   help="{m_id: domain} file(s) from the Qwen classifier; picks the "
                        "few-shot examples per paper (default: DOMAINS in .env; none -> mixed)")
    a.add_argument("--desc", required=True, help="short description of this run")
    a.add_argument("--model", default=DEFAULT_MODEL)
    a.add_argument("--dry-run", action="store_true", help="write the files, do not upload")
    b = sub.add_parser("download", help="download results if the batch is complete")
    b.add_argument("run_id")
    b.add_argument("--watch", type=int, default=0, metavar="SEC",
                   help="re-check every SEC seconds until the batch ends")
    args = ap.parse_args()

    if args.cmd == "create":
        if (args.n_m is None) == (args.ids is None):
            ap.error("create needs either n_m or --ids, not both")
        create(args.n_m, args.desc, args.model, args.dry_run, args.ids, args.data,
               args.domains)
    else:
        download(args.run_id, args.watch)
