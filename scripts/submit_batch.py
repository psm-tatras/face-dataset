"""OpenAI Batch job for FACET: one request per (M, R) pair.

Usage:
    python scripts/submit_batch.py create 10 [--model gpt-5.4-mini] [--dry-run]
    python scripts/submit_batch.py download <batch_id> <out_dir>
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils import prompts as P  # noqa: E402

load_dotenv(ROOT / ".env", override=True)


def create(n_m: int, model: str, dry_run: bool = False) -> None:
    """Build one chat request per (M, R) pair of the first n_m papers and submit them."""
    files = sorted(Path(os.environ["M_ARCHIVE"]).rglob("*.json"))[:n_m]
    lines = []
    for f in files:
        d = json.loads(f.read_text())
        m_id = f.stem.removesuffix("_he")
        for r_id, r in d["refs"].items():
            prompt = P.build_prompt(d["m_title"], d["m_abstract"], r["ref_title"], r["ref_abstract"])
            lines.append({
                "custom_id": f"{m_id}__{r_id}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model,
                    "messages": [{"role": "system", "content": P.SYSTEM_PROMPT},
                                 {"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                },
            })

    out = ROOT / "outputs" / "batches" / f"{time.strftime('%Y%m%d-%H%M%S')}__{model}__{P.PROMPT_VERSION}__m{len(files)}"
    out.mkdir(parents=True, exist_ok=True)
    jsonl = out / "requests.jsonl"
    jsonl.write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in lines))
    print(f"{len(files)} papers, {len(lines)} requests -> {jsonl}")
    if dry_run:
        return

    client = OpenAI()
    upload = client.files.create(file=jsonl.open("rb"), purpose="batch")
    batch = client.batches.create(
        input_file_id=upload.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"prompt_version": P.PROMPT_VERSION, "model": model, "n_m": str(len(files))},
    )
    (out / "batch.json").write_text(batch.model_dump_json(indent=1))
    print(f"batch {batch.id} ({batch.status}); saved {out / 'batch.json'}")


def download(batch_id: str, out_dir: str) -> None:
    """If the batch is complete, save the raw output and the parsed grades to out_dir."""
    client = OpenAI()
    batch = client.batches.retrieve(batch_id)
    c = batch.request_counts
    print(f"batch {batch_id}: {batch.status} ({c.completed}/{c.total} done, {c.failed} failed)")
    if batch.status != "completed":
        return

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "batch.json").write_text(batch.model_dump_json(indent=1))
    if batch.error_file_id:
        (out / "errors.jsonl").write_text(client.files.content(batch.error_file_id).text)
    if not batch.output_file_id:
        print("no output file (all requests failed?); see errors.jsonl")
        return
    raw = client.files.content(batch.output_file_id).text
    (out / "output.jsonl").write_text(raw)

    n_ok = 0
    with open(out / "records.jsonl", "w") as f:
        for line in raw.splitlines():
            row = json.loads(line)
            m_id, r_id = row["custom_id"].split("__")
            rec = {"m_id": m_id, "r_id": r_id, "prompt_version": P.PROMPT_VERSION}
            try:
                body = row["response"]["body"]
                rec["model"] = body["model"]
                parsed = P.parse_reply(body["choices"][0]["message"]["content"])
                rec["aspects"] = {a: parsed[a] for a in P.ASPECTS}
                rec["overall"] = parsed["OVERALL"]
                n_ok += 1
            except (KeyError, TypeError, IndexError, ValueError) as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{n_ok} parsed, {len(raw.splitlines()) - n_ok} unusable -> {out / 'records.jsonl'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("create", help="build and submit a batch")
    a.add_argument("n_m", type=int, help="number of citing papers (first N by id)")
    a.add_argument("--model", default=os.getenv("OPENAI_MODEL") or "gpt-5.4-mini")
    a.add_argument("--dry-run", action="store_true", help="write the JSONL, do not upload")
    b = sub.add_parser("download", help="download results if the batch is complete")
    b.add_argument("batch_id")
    b.add_argument("out_dir")
    args = ap.parse_args()

    if args.cmd == "create":
        create(args.n_m, args.model, args.dry_run)
    else:
        download(args.batch_id, args.out_dir)
