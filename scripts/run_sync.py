"""FACET grading through the regular (synchronous) Chat Completions API.

Same pairs, prompt and files as submit_batch.py, but requests are sent directly
in parallel under the account's tokens-per-minute limit instead of as an
OpenAI batch: about 2x the batch price per uncached token, and hours instead
of days for a large run. The run folder is identical (run.json, pairs.jsonl,
requests.jsonl, output.jsonl, errors.jsonl, records.jsonl, failed_ids.txt,
missing_ids.txt) and graded pairs go to processed_ids.txt, so analysis code
and later submit_batch.py runs see no difference.

Usage:
    python scripts/run_sync.py create 5000 -i 10K-data/facet_5K_1 \\
        --domains 10K-data/qwen_domains_5K_1.json --desc "5K_1 full, sync"
    python scripts/run_sync.py resume <run_id>      # after Ctrl-C or a crash
    python scripts/run_sync.py finalize <run_id>    # stop for good; unsent pairs -> missing

create takes every option of submit_batch.py create (--ids, --min-conf, ...)
plus the rate options below. Responses are appended to output.jsonl as they
arrive, so an interrupted run loses nothing: resume sends only what is not
in output.jsonl yet. Until a run is finished or finalized its pairs count as
pending, so other create calls do not send them again.

When the account runs out of quota (insufficient_quota and similar) the run
stops and is finalized; pairs not graded stay unprocessed and the next create
picks them up. Requests that fail with a transient error (rate limit, server
error, timeout) are retried with backoff; after MAX_TRIES, or at once for
errors like 400, they go to errors.jsonl and failed_ids.txt. As with a batch,
the run then finishes and failed pairs stay unprocessed, so the next create
sends them again.
"""

import argparse
import asyncio
import json
import random
import sys
import time
from collections import deque
from pathlib import Path

import openai
from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
import submit_batch as SB  # noqa: E402  (also loads .env and utils.prompts)

# gpt-6-luna list prices, USD per 1M tokens, for the running cost estimate only.
# Cache writes cost 1.25x the input rate (OpenAI prompt-caching guide).
PRICE_INPUT, PRICE_CACHED, PRICE_OUTPUT = 0.10, 0.01, 0.50
PRICE_CACHE_WRITE = 1.25 * PRICE_INPUT
MAX_TRIES = 6           # per request, for rate-limit / server / timeout errors
REPORT_EVERY = 30       # seconds between progress lines


class RateLimiter:
    """Client-side sliding 60 s window over estimated tokens and requests."""

    def __init__(self, tpm: int, rpm: int):
        self.tpm, self.rpm = tpm, rpm
        self.window: deque[tuple[float, int]] = deque()
        self.tokens = 0

    async def acquire(self, tokens: int) -> None:
        while True:
            now = time.monotonic()
            while self.window and now - self.window[0][0] > 60:
                self.tokens -= self.window.popleft()[1]
            if self.tokens + tokens <= self.tpm and len(self.window) < self.rpm:
                self.window.append((now, tokens))
                self.tokens += tokens
                return
            await asyncio.sleep(0.25)


def _estimate_tokens(body: dict) -> int:
    """Rough prompt size (about 3.5 characters per token) plus room for the reply."""
    chars = sum(len(m["content"]) for m in body["messages"])
    return int(chars / 3.5) + 400


def _ids_in(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l)["custom_id"] for l in path.read_text().splitlines() if l.strip()}


def _error_info(e: Exception) -> tuple[str, str]:
    code = getattr(e, "code", None) or getattr(e, "type", None) or type(e).__name__
    return str(code), str(e)[:500]


async def _run(out: Path, tpm: int, rpm: int, concurrency: int) -> str:
    """Send every request of the run not yet in output.jsonl. Returns the final status."""
    done = _ids_in(out / "output.jsonl")
    total = sum(1 for _ in (out / "requests.jsonl").open())
    todo = total - len(done)
    print(f"{len(done)} of {total} requests already answered; sending {todo} "
          f"(<= {tpm:,} tokens/min, <= {rpm:,} requests/min, {concurrency} in parallel)")
    if not todo:
        return "completed"

    def pending():
        with (out / "requests.jsonl").open() as f:
            for line in f:
                req = json.loads(line)
                if req["custom_id"] not in done:
                    yield req

    queue = pending()
    limiter = RateLimiter(tpm, rpm)
    client = AsyncOpenAI(max_retries=0, timeout=120)
    stop = asyncio.Event()
    stats = {"ok": 0, "err": 0, "retries": 0, "in": 0, "cached": 0, "written": 0,
             "out": 0, "reasoning": 0}
    t0 = time.monotonic()
    out_f = (out / "output.jsonl").open("a", buffering=1)
    err_f = (out / "errors.jsonl").open("a", buffering=1)

    async def one(req: dict) -> None:
        cid, body = req["custom_id"], req["body"]
        est = _estimate_tokens(body)
        for attempt in range(1, MAX_TRIES + 1):
            if stop.is_set():
                return
            await limiter.acquire(est)
            try:
                resp = await client.chat.completions.create(**body)
            except openai.RateLimitError as e:
                code, msg = _error_info(e)
                if code in SB.TOKEN_ERRORS:            # out of quota: everything else would fail too
                    err_f.write(json.dumps({"custom_id": cid, "error": {"code": code, "message": msg}}) + "\n")
                    stats["err"] += 1
                    if not stop.is_set():
                        print(f"  {code}: stopping the run (top up, then run create again)")
                    stop.set()
                    return
                wait = getattr(getattr(e, "response", None), "headers", {}).get("retry-after")
                delay = float(wait) if wait else min(60, 2 ** attempt)
            except (openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError) as e:
                code, msg = _error_info(e)
                delay = min(60, 2 ** attempt)
            except openai.APIStatusError as e:         # 400 and similar: retrying will not help
                code, msg = _error_info(e)
                err_f.write(json.dumps({"custom_id": cid, "error": {"code": code, "message": msg}}) + "\n")
                stats["err"] += 1
                return
            else:
                out_f.write(json.dumps({"custom_id": cid,
                                        "response": {"status_code": 200, "body": resp.model_dump()}},
                                       ensure_ascii=False) + "\n")
                u = resp.usage
                if u is not None:
                    pd = getattr(u, "prompt_tokens_details", None)
                    cd = getattr(u, "completion_tokens_details", None)
                    stats["in"] += u.prompt_tokens
                    stats["cached"] += getattr(pd, "cached_tokens", 0) or 0
                    stats["written"] += getattr(pd, "cache_write_tokens", 0) or 0
                    stats["out"] += u.completion_tokens
                    stats["reasoning"] += getattr(cd, "reasoning_tokens", 0) or 0
                stats["ok"] += 1
                return
            stats["retries"] += 1
            if attempt < MAX_TRIES:
                await asyncio.sleep(delay * (0.5 + random.random()))
        err_f.write(json.dumps({"custom_id": cid, "error": {"code": code, "message": msg}}) + "\n")
        stats["err"] += 1

    async def worker() -> None:
        while not stop.is_set():
            req = next(queue, None)
            if req is None:
                return
            await one(req)

    def report() -> None:
        n = stats["ok"] + stats["err"]
        mins = (time.monotonic() - t0) / 60
        rate = n / mins if mins else 0
        eta = (todo - n) / rate if rate else float("inf")
        plain = stats["in"] - stats["cached"] - stats["written"]
        cost = (plain * PRICE_INPUT + stats["cached"] * PRICE_CACHED
                + stats["written"] * PRICE_CACHE_WRITE + stats["out"] * PRICE_OUTPUT) / 1e6
        share = lambda k, of: stats[k] / stats[of] if stats[of] else 0
        print(f"  {n}/{todo} ({stats['err']} failed, {stats['retries']} retries) | "
              f"{rate:.0f} req/min, ETA {eta:.0f} min | {stats['in'] / 1e6:.1f}M in "
              f"({share('cached', 'in'):.0%} cache read, {share('written', 'in'):.0%} cache write), "
              f"{stats['out'] / 1e6:.2f}M out ({share('reasoning', 'out'):.0%} reasoning) | ~${cost:.2f}")

    async def reporter() -> None:
        while True:
            await asyncio.sleep(REPORT_EVERY)
            report()

    rep = asyncio.create_task(reporter())
    try:
        await asyncio.gather(*(worker() for _ in range(concurrency)))
    finally:
        rep.cancel()
        report()
        out_f.close()
        err_f.close()
    return "stopped" if stop.is_set() else "completed"


def _finish(out: Path, status: str) -> None:
    """Write records etc. through submit_batch.save_results, exactly as download does."""
    run = json.loads((out / "run.json").read_text())
    raw = (out / "output.jsonl").read_text() if (out / "output.jsonl").exists() else ""
    answered = _ids_in(out / "output.jsonl")
    failed = [cid for cid in dict.fromkeys(json.loads(l)["custom_id"] for l in
              ((out / "errors.jsonl").read_text().splitlines() if (out / "errors.jsonl").exists() else [])
              if l.strip())
              if cid not in answered]                  # a later retry may have succeeded
    SB.save_results(out, run, raw, failed, status)


def run_dir(run_id: str) -> Path:
    out = SB.BATCH_DIR / run_id
    if not (out / "run.json").exists():
        sys.exit(f"no run {run_id} in {SB.BATCH_DIR}")
    run = json.loads((out / "run.json").read_text())
    if run.get("mode") != "sync":
        sys.exit(f"run {run_id} is not a run_sync.py run")
    if run.get("ended_utc"):
        sys.exit(f"run {run_id} already finished ({run.get('final_status')})")
    return out


def execute(out: Path, args) -> None:
    try:
        status = asyncio.run(_run(out, args.tpm, args.rpm, args.concurrency))
    except KeyboardInterrupt:
        print(f"\ninterrupted; answers so far are saved. Continue with: "
              f"python scripts/run_sync.py resume {out.name}")
        return
    _finish(out, status)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rate = argparse.ArgumentParser(add_help=False)
    rate.add_argument("--tpm", type=int, default=1_800_000,
                      help="tokens per minute to stay under (default 1.8M: 90%% of a 2M limit)")
    rate.add_argument("--rpm", type=int, default=4_500,
                      help="requests per minute to stay under (default 4500: 90%% of 5000)")
    rate.add_argument("--concurrency", type=int, default=64, help="requests in flight (default 64)")
    c = sub.add_parser("create", parents=[rate], help="build a run and send it")
    SB.add_create_args(c)
    r = sub.add_parser("resume", parents=[rate], help="continue an interrupted run")
    r.add_argument("run_id")
    f = sub.add_parser("finalize", help="stop a run for good and write its records")
    f.add_argument("run_id")
    args = ap.parse_args()

    if args.cmd == "create":
        run_id = SB.create_from_args(ap, args, dry_run=True)   # builds the files, uploads nothing
        out = SB.BATCH_DIR / run_id
        run = json.loads((out / "run.json").read_text())
        run.update(mode="sync", dry_run=False)                 # pending until finished
        (out / "run.json").write_text(json.dumps(run, indent=1, ensure_ascii=False))
        execute(out, args)
    elif args.cmd == "resume":
        execute(run_dir(args.run_id), args)
    else:
        out = run_dir(args.run_id)
        _finish(out, "finalized")
