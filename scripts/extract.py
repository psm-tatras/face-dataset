"""Extract the aspect spans (TASK, METHOD, RESULT, POSITIONING) of every M paper
in a folder, with the extractive prompt in utils/prompts.py and gpt-6-luna.

One request per M file. With --refs, also one request per distinct reference
(R) of those M papers, each extracted once however many M papers cite it.
M papers that look like
reviews, surveys, lecture notes or talks (submit_batch.review_reason, the same
check the grading scripts use) are skipped unless --keep-reviews is given. Requests go through the
regular Chat Completions API in parallel, under the same rate limits and
retry rules as run_sync.py. Every reply is checked by prompts.parse_extraction:
spans must be verbatim substrings of the abstract; ones that are not are kept
under "rejected", never repaired.

Usage:
    python scripts/extract.py 10K-data/facet_5K_1 --limit 30 --reasoning-effort low   # pilot
    python scripts/extract.py 10K-data/facet_5K_1 --reasoning-effort low              # all
    python scripts/extract.py 10K-data/facet_5K_1 --dry-run                           # count only
    python scripts/extract.py 3K-data/aspect --refs --reasoning-effort low            # M + references

Output, in outputs/extractions/<folder name>/ (or --out):
    extractions.jsonl  one line per M: m_id, file, model, prompt_version, aspects
                       {aspect: [{text, start, end}]}, rejected [{aspect, text}],
                       usage. start/end are character offsets into m_abstract.
    errors.jsonl       M papers that failed in the last run (API error, or a reply
                       that is not usable JSON; its text is kept in "raw").
    ref_extractions.jsonl, ref_errors.jsonl   the same for references (--refs):
                       r_id, cited_by [m_id], title, abstract, aspects, ...
                       (start/end are offsets into the abstract stored in the row)
Re-running the same command sends only the M papers not yet in extractions.jsonl,
so it resumes after Ctrl-C and retries failures. An output folder holds one
prompt version and model; after changing the prompt, use a new --out.

Processed ids: every M extracted successfully is appended to
    outputs/extractions/processed_ids__<prompt version>__<model>.txt
(one m_id per line, whatever folder or --out it was run with). Papers in that
list are skipped in every later run with the same prompt version and model, so
overlapping folders are never extracted twice. --reprocess ignores the list
(papers already in this --out folder are still skipped). A new prompt version
gets a new list, so it starts from zero. References have their own list,
processed_ref_ids__<prompt version>__<model>.txt. Review papers are skipped only
as M papers: a reference is extracted whatever it is, and only references of
M papers that are themselves extracted are sent.
"""

import argparse
import asyncio
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_sync as RS      # noqa: E402  (rate limiter, OpenAI client, prices)
import submit_batch as SB  # noqa: E402  (loads .env, paper reader, utils.prompts)

P = SB.P
OUT_ROOT = SB.ROOT / "outputs" / "extractions"
AVG_OUT_TOKENS = 500       # rate-limiter guess for output tokens until replies arrive


# Files and id field for each kind of paper: M (citing) and R (reference).
KINDS = {
    "M": {"out": "extractions.jsonl", "err": "errors.jsonl", "key": "m_id",
          "list": "processed_ids"},
    "R": {"out": "ref_extractions.jsonl", "err": "ref_errors.jsonl", "key": "r_id",
          "list": "processed_ref_ids"},
}


def processed_file(model: str, kind: str = "M") -> Path:
    """The processed list of this kind for the current extraction prompt version and model."""
    tag = re.sub(r"[^A-Za-z0-9._-]", "_", f"{P.EXTRACT_PROMPT_VERSION}__{model}")
    return OUT_ROOT / f"{KINDS[kind]['list']}__{tag}.txt"


def read_processed(model: str, kind: str = "M") -> set[str]:
    f = processed_file(model, kind)
    if not f.exists():
        return set()
    return {l.strip() for l in f.read_text().splitlines() if l.strip()}


def write_processed(ids: set[str], model: str, kind: str = "M") -> None:
    """Rewrite the list sorted and without duplicates."""
    f = processed_file(model, kind)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("".join(i + "\n" for i in sorted(ids)))


def load_papers(folder: Path, keep_reviews: bool = False) -> tuple[list[dict], list[dict], dict]:
    """Every M paper under folder (recursive *.json), in file-name order, and the
    distinct references of those M papers (cited_by lists the citing M ids)."""
    papers, skipped = [], {"example_m": [], "no_abstract": [], "review": [], "unreadable": []}
    refs: dict[str, dict] = {}
    seen = set()
    for f in sorted(folder.rglob("*.json"), key=lambda f: f.name):
        try:
            m_id, title, abstract, m_refs = SB.load_paper(f)
        except (json.JSONDecodeError, KeyError, AttributeError, TypeError):
            skipped["unreadable"].append(str(f))
            continue
        if m_id in seen:
            continue
        seen.add(m_id)
        if m_id in P.EXAMPLE_M_IDS:          # its spans are in the prompt
            skipped["example_m"].append(m_id)
        elif not abstract:
            skipped["no_abstract"].append(m_id)
        elif not keep_reviews and (why := SB.review_reason(title or "", abstract)):
            skipped["review"].append(f"{m_id} ({why})")
        else:
            papers.append({"id": m_id, "title": title, "abstract": abstract,
                           "row": {"m_id": m_id, "file": str(f.relative_to(folder))}})
            for r_id, r_title, r_abs, _ in m_refs:
                if r_id in refs:
                    refs[r_id]["row"]["cited_by"].append(m_id)
                elif r_abs:
                    refs[r_id] = {"id": r_id, "title": r_title, "abstract": r_abs,
                                  "row": {"r_id": r_id, "cited_by": [m_id],
                                          "title": r_title, "abstract": r_abs}}
                else:
                    skipped.setdefault("ref_no_abstract", []).append(r_id)
    return papers, sorted(refs.values(), key=lambda r: r["id"]), skipped


def request_body(paper: dict, model: str, reasoning_effort: str | None) -> dict:
    body = {"model": model,
            "messages": P.build_extraction_messages(paper["title"], paper["abstract"]),
            "prompt_cache_key": P.extraction_cache_key(),
            "response_format": {"type": "json_object"}}
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    return body


def done_ids(path: Path, model: str, key: str = "m_id") -> set[str]:
    """Ids already extracted in this file; exits if it holds another prompt or model."""
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if (row["prompt_version"], row["model"]) != (P.EXTRACT_PROMPT_VERSION, model):
            sys.exit(f"{path} holds {row['prompt_version']} / {row['model']}, not "
                     f"{P.EXTRACT_PROMPT_VERSION} / {model}: choose another --out")
        ids.add(row[key])
    return ids


async def run(papers: list[dict], out: Path, kind: str, model: str, reasoning_effort: str | None,
              tpm: int, rpm: int, concurrency: int) -> dict:
    api = RS.OpenAIClient()
    limiter = RS.RateLimiter(tpm, rpm, None)
    stop = asyncio.Event()
    stats = {"ok": 0, "err": 0, "retries": 0, "in": 0, "cached": 0, "written": 0,
             "out": 0, "reasoning": 0, "spans": 0, "rejected": 0, "empty": dict.fromkeys(P.ASPECTS, 0)}
    t0 = time.monotonic()
    queue = iter(papers)
    out_f = (out / KINDS[kind]["out"]).open("a", buffering=1)
    err_f = (out / KINDS[kind]["err"]).open("w", buffering=1)
    # appended as each paper succeeds, so Ctrl-C or a crash loses nothing
    processed_file(model, kind).parent.mkdir(parents=True, exist_ok=True)
    proc_f = processed_file(model, kind).open("a", buffering=1)

    def fail(paper: dict, code: str, msg: str, raw: str | None = None) -> None:
        row = {**paper["row"], "error": {"code": code, "message": msg}}
        if raw is not None:
            row["raw"] = raw
        err_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats["err"] += 1

    async def one(paper: dict) -> None:
        body = request_body(paper, model, reasoning_effort)
        est = RS._estimate_tokens("openai", body)
        tries = rate_tries = 0
        while not stop.is_set():
            avg_out = stats["out"] // stats["ok"] if stats["ok"] else AVG_OUT_TOKENS
            await limiter.acquire(est, avg_out)
            try:
                resp = await api.send(body)
            except Exception as e:                       # classify re-raises anything unexpected
                kind, code, msg, wait = api.classify(e)
                if kind == "stop":                       # quota, key: everything else would fail too
                    fail(paper, code, msg)
                    if not stop.is_set():
                        print(f"  {code}: stopping ({msg[:200]})")
                    stop.set()
                    return
                if kind == "fail":
                    return fail(paper, code, msg)
                stats["retries"] += 1
                if kind == "rate":
                    rate_tries += 1
                    if rate_tries >= RS.MAX_RATE_TRIES:
                        return fail(paper, code, msg)
                    delay = wait if wait is not None else min(60, 2 ** min(rate_tries, 6))
                else:
                    tries += 1
                    if tries >= RS.MAX_TRIES:
                        return fail(paper, code, msg)
                    delay = wait if wait is not None else min(60, 2 ** tries)
                await asyncio.sleep(delay * (0.5 + random.random()))
                continue
            usage = api.usage(resp)
            for k, v in usage.items():
                stats[k] += v
            text = resp.choices[0].message.content or ""
            try:
                parsed = P.parse_extraction(text, paper["abstract"])
            except (ValueError, json.JSONDecodeError) as e:
                return fail(paper, "bad_reply", str(e), raw=text)
            row = {**paper["row"], "model": resp.model or model,
                   "prompt_version": P.EXTRACT_PROMPT_VERSION,
                   "reasoning_effort": reasoning_effort, **parsed, "usage": usage}
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            proc_f.write(paper["id"] + "\n")
            stats["ok"] += 1
            stats["spans"] += sum(len(v) for v in parsed["aspects"].values())
            stats["rejected"] += len(parsed["rejected"])
            for a, v in parsed["aspects"].items():
                stats["empty"][a] += not v
            return

    async def worker() -> None:
        while not stop.is_set():
            paper = next(queue, None)
            if paper is None:
                return
            await one(paper)

    def report() -> None:
        n, ok = stats["ok"] + stats["err"], stats["ok"]
        mins = (time.monotonic() - t0) / 60
        rate = n / mins if mins else 0
        eta = (len(papers) - n) / rate if rate else float("inf")
        p_in, p_read, p_out = RS.PRICES.get(model, (0, 0, 0))
        plain = stats["in"] - stats["cached"] - stats["written"]
        cost = (plain * p_in + stats["cached"] * p_read + stats["written"] * 1.25 * p_in
                + stats["out"] * p_out) / 1e6
        share = lambda a, b: a / b if b else 0
        empty = ", ".join(f"{a[:3]} {share(c, ok):.0%}" for a, c in stats["empty"].items())
        print(f"  {kind} {n}/{len(papers)} ({stats['err']} failed, {stats['retries']} retries) | "
              f"{rate:.0f} papers/min, ETA {eta:.0f} min | {share(stats['cached'], stats['in']):.0%} "
              f"cache read, {share(stats['out'], ok):.0f} out/reply "
              f"({share(stats['reasoning'], stats['out']):.0%} reasoning) | "
              f"{share(stats['spans'], ok):.1f} spans/paper, {stats['rejected']} rejected | "
              f"empty: {empty} | ~${cost:.2f}")

    async def reporter() -> None:
        while True:
            await asyncio.sleep(RS.REPORT_EVERY)
            report()

    rep = asyncio.create_task(reporter())
    try:
        await asyncio.gather(*(worker() for _ in range(concurrency)))
    finally:
        rep.cancel()
        report()
        out_f.close()
        err_f.close()
        proc_f.close()
        write_processed(read_processed(model, kind), model, kind)   # sort and drop duplicates
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", help="folder of M json files (searched recursively)")
    ap.add_argument("--out", help="output folder (default outputs/extractions/<folder name>)")
    ap.add_argument("--model", default=SB.DEFAULT_MODEL, help=f"default {SB.DEFAULT_MODEL}")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high"],
                    help="sent as reasoning_effort (low worked for grading; minimal is rejected)")
    ap.add_argument("--limit", type=int, help="send at most this many papers (for a pilot)")
    ap.add_argument("--dry-run", action="store_true", help="count papers and stop")
    ap.add_argument("--keep-reviews", action="store_true",
                    help="also extract M papers that look like reviews/surveys (skipped by default)")
    ap.add_argument("--refs", action="store_true",
                    help="also extract the references of the M papers (each distinct one once)")
    ap.add_argument("--reprocess", action="store_true",
                    help="ignore the processed-ids list (still skips papers already in --out)")
    ap.add_argument("--tpm", type=int, default=RS.DEFAULTS["openai"]["tpm"])
    ap.add_argument("--rpm", type=int, default=RS.DEFAULTS["openai"]["rpm"])
    ap.add_argument("--concurrency", type=int, default=64)
    args = ap.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        sys.exit(f"no folder {folder}")
    out = Path(args.out) if args.out else OUT_ROOT / folder.resolve().name
    out.mkdir(parents=True, exist_ok=True)

    papers, refs, skipped = load_papers(folder, args.keep_reviews)
    for k, v in skipped.items():
        if v:
            print(f"  skipped {len(v)} ({k}): {', '.join(v[:5])}{' ...' if len(v) > 5 else ''}")
    plan = [("M", papers)] + ([("R", refs)] if args.refs else [])
    todos = []
    for kind, items in plan:
        k = KINDS[kind]
        done = done_ids(out / k["out"], args.model, k["key"])
        processed = read_processed(args.model, kind)
        if done - processed:            # extracted before the list existed, or list edited
            processed |= done
            if not args.dry_run:
                write_processed(processed, args.model, kind)
        skip = done if args.reprocess else done | processed
        todo = [p for p in items if p["id"] not in skip]
        n_elsewhere = sum(p["id"] in processed and p["id"] not in done for p in items)
        if args.limit:
            todo = todo[:args.limit]
        what = "M papers" if kind == "M" else "distinct references of them"
        print(f"{folder}: {len(items)} {what} to extract; {len(done)} already in "
              f"{out / k['out']}; {n_elsewhere} extracted in other runs "
              f"({'re-sent: --reprocess' if args.reprocess else 'skipped'}, list "
              f"{processed_file(args.model, kind)}); sending {len(todo)}")
        todos.append((kind, todo))
    if args.dry_run or not any(t for _, t in todos):
        return
    print(f"model {args.model}, prompt {P.EXTRACT_PROMPT_VERSION}, "
          f"reasoning_effort {args.reasoning_effort or 'default'}")
    for kind, todo in todos:
        if not todo:
            continue
        try:
            stats = asyncio.run(run(todo, out, kind, args.model, args.reasoning_effort,
                                    args.tpm, args.rpm, args.concurrency))
        except KeyboardInterrupt:
            print("\ninterrupted; extractions so far are saved. Run the same command to continue.")
            return
        if stats["err"]:
            print(f"{stats['err']} {kind} papers failed (see {out / KINDS[kind]['err']}); "
                  "run the same command to retry them")


if __name__ == "__main__":
    main()
