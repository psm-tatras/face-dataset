"""OpenAI Batch job for FACET: one request per (M, R) pair.

Every run gets a UUID as its run id; its folder is outputs/batches/<run_id>/.

Usage:
    python scripts/submit_batch.py create 10 --desc "Luna v1.3.1, first 10 papers" [--model gpt-6-luna] [--dry-run]
    python scripts/submit_batch.py download <run_id> [--watch 300]

download cancels a running batch as soon as requests fail (tokens/quota
exhausted) and saves whatever finished; --watch keeps checking until it ends.

Files in outputs/batches/<run_id>/:
    run.json        run id, description, model, prompt version, counts, skipped items
    pairs.jsonl     one line per request: custom_id, m_id, r_id, cosine, bm25
    requests.jsonl  the batch input uploaded to OpenAI
    batch.json      OpenAI batch object (create, then refreshed by download)
    output.jsonl    raw OpenAI output            (download)
    errors.jsonl    OpenAI error file, if any    (download)
    records.jsonl   parsed grades + cosine/bm25  (download)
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
ENDED = {"completed", "failed", "expired", "cancelled"}
# Error codes meaning the account ran out of tokens / quota / budget.
TOKEN_ERRORS = {"insufficient_quota", "billing_hard_limit_reached", "token_limit_exceeded"}
DEFAULT_MODEL = os.getenv("OPENAI_MODEL") or "gpt-6-luna"


def _text(x) -> str:
    return x.strip() if isinstance(x, str) else ""


def create(n_m: int, desc: str, model: str, dry_run: bool = False) -> None:
    """Build one chat request per (M, R) pair of the first n_m usable papers and submit them."""
    run_id = str(uuid.uuid4())
    files = sorted(Path(os.environ["M_ARCHIVE"]).rglob("*.json"))

    lines, pairs, used = [], [], []
    skipped = {"example_m": [], "m_no_abstract": [], "r_no_abstract": []}
    for f in files:
        if len(used) == n_m:
            break
        m_id = f.stem.removesuffix("_he")
        if m_id in P.EXAMPLE_M_IDS:          # few-shot example papers never get graded
            skipped["example_m"].append(m_id)
            continue
        d = json.loads(f.read_text())
        m_title, m_abs = _text(d.get("m_title")), _text(d.get("m_abstract"))
        if not m_abs:
            skipped["m_no_abstract"].append(m_id)
            continue
        used.append(m_id)
        for r_id, r in d["refs"].items():
            r_abs = _text(r.get("ref_abstract"))
            if not r_abs:
                skipped["r_no_abstract"].append(f"{m_id}__{r_id}")
                continue
            custom_id = f"{m_id}__{r_id}"
            prompt = P.build_prompt(m_title, m_abs, _text(r.get("ref_title")), r_abs)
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
                          "cosine": r.get("ref_cosine"), "bm25": r.get("ref_bm25")})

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
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "prompt_version": P.PROMPT_VERSION,
        "m_ids": used,
        "n_requests": len(lines),
        "skipped": {k: v for k, v in skipped.items() if v},
        "dry_run": dry_run,
    }
    print(f"run {run_id}: {len(used)} papers, {len(lines)} requests -> {out}")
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
    while True:
        batch = client.batches.retrieve(run["openai_batch_id"])
        c = batch.request_counts
        print(f"run {run_id} [{run['description']}]: {batch.status} "
              f"({c.completed}/{c.total} done, {c.failed} failed)")
        (out / "batch.json").write_text(batch.model_dump_json(indent=1))

        if batch.status == "in_progress" and c.failed:
            client.batches.cancel(batch.id)
            print("  requests are failing (tokens/quota exhausted?) -> batch cancelled; "
                  "finished results are kept")
        if batch.status in ENDED or not watch:
            break
        time.sleep(watch)

    if batch.status == "failed":                 # rejected as a whole, e.g. token_limit_exceeded
        for e in (batch.errors.data if batch.errors else []):
            print(f"  batch error {e.code}: {e.message}")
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
        print("no output file (no request finished); see errors.jsonl")
        return
    raw = client.files.content(batch.output_file_id).text
    (out / "output.jsonl").write_text(raw)

    meta = {}
    for line in (out / "pairs.jsonl").read_text().splitlines():
        p = json.loads(line)
        meta[p["custom_id"]] = p

    n_ok = 0
    with open(out / "records.jsonl", "w") as f:
        for line in raw.splitlines():
            row = json.loads(line)
            cid = row["custom_id"]
            p = meta.get(cid, {})
            rec = {"run_id": run_id, "m_id": p.get("m_id"), "r_id": p.get("r_id"),
                   "cosine": p.get("cosine"), "bm25": p.get("bm25"),
                   "prompt_version": run["prompt_version"]}
            try:
                body = row["response"]["body"]
                rec["model"] = body["model"]
                parsed = P.parse_reply(body["choices"][0]["message"]["content"])
                rec["aspects"] = {a: parsed[a] for a in P.ASPECTS}
                rec["overall"] = parsed["OVERALL"]
                n_ok += 1
            except (KeyError, TypeError, IndexError, ValueError) as e:
                rec["error"] = f"{type(e).__name__}: {e}"
                failed.append(cid)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if failed:
        (out / "failed_ids.txt").write_text("\n".join(failed) + "\n")
    n_missing = run["n_requests"] - len(raw.splitlines()) - n_err
    print(f"{n_ok} parsed, {len(failed)} failed/unusable -> {out / 'records.jsonl'}")
    if n_missing > 0:
        print(f"  {n_missing} requests never ran (batch {batch.status}); "
              "pairs.jsonl minus records.jsonl lists them")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("create", help="build and submit a batch")
    a.add_argument("n_m", type=int, help="number of citing papers (first N usable, by file name)")
    a.add_argument("--desc", required=True, help="short description of this run")
    a.add_argument("--model", default=DEFAULT_MODEL)
    a.add_argument("--dry-run", action="store_true", help="write the files, do not upload")
    b = sub.add_parser("download", help="download results if the batch is complete")
    b.add_argument("run_id")
    b.add_argument("--watch", type=int, default=0, metavar="SEC",
                   help="re-check every SEC seconds until the batch ends")
    args = ap.parse_args()

    if args.cmd == "create":
        create(args.n_m, args.desc, args.model, args.dry_run)
    else:
        download(args.run_id, args.watch)
