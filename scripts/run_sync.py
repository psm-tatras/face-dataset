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
    python scripts/run_sync.py create 2500 -i 10K-data/facet_5K_1 \\
        --domains 10K-data/qwen_domains_5K_1.json --provider anthropic \\
        --reasoning-effort low --desc "5K_1, second judge (Haiku)"
    python scripts/run_sync.py resume <run_id>      # after Ctrl-C or a crash
    python scripts/run_sync.py finalize <run_id>    # stop for good; unsent pairs -> missing

create takes every option of submit_batch.py create (--ids, --min-conf, ...)
plus the rate options below. --provider anthropic grades with Claude (default
claude-haiku-5-5): the shared instructions and examples go in a system prompt
with a cache breakpoint, --reasoning-effort sets output_config.effort and
--no-thinking turns thinking off (not possible on claude-opus-5-5; Sonnet 5.5
uses its between_tools mode). Requests to claude-opus-5-5 and claude-sonnet-5-5
carry server-side refusal fallbacks: if Claude declines a pair on safety grounds,
the API re-grades it with a fallback model and records keep the model that
answered. Credentials: ANTHROPIC_API_KEY in .env, or `ant auth login`. Each judging model keeps its own processed
list (processed_ids.txt for gpt-6-luna, processed_ids__<model>.txt otherwise),
so a second judge grades the same pairs as the first. Responses are appended to output.jsonl as they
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import submit_batch as SB  # noqa: E402  (also loads .env and utils.prompts)

# List prices, USD per 1M tokens: (input, cache read, output), for the running cost
# estimate only. Cache writes cost 1.25x the input rate. Haiku 5.5's price is for
# prompts up to 100K tokens (ours are ~6K).
PRICES = {"gpt-6-luna": (0.10, 0.01, 0.50),
          "claude-haiku-5-5": (0.10, 0.01, 0.50),
          "claude-sonnet-5-5": (2.00, 0.10, 10.00),
          "claude-opus-5-5": (4.00, 0.20, 20.00)}
MAX_TRIES = 6           # per request, for server / timeout errors
MAX_RATE_TRIES = 30     # per request, for 429 rate/ramp limits (they clear on their own)
REPORT_EVERY = 30       # seconds between progress lines
RAMP_SECONDS = 180      # limits rise from 20% to 100% over this, to avoid ramp-limit 429s
# Defaults per provider: 90% of OpenAI's 2M TPM / 5,000 RPM; for Anthropic's Start
# tier (Haiku 5.5: 4,000 RPM, 2M input TPM counting only uncached input, 400K output TPM).
DEFAULTS = {"openai": dict(tpm=1_800_000, rpm=4_500, otpm=None),
            "anthropic": dict(tpm=1_800_000, rpm=3_500, otpm=360_000)}


class RateLimiter:
    """Client-side sliding 60 s window over estimated input tokens, output tokens
    and requests, with a linear warm-up so the first minutes do not burst."""

    def __init__(self, tpm: int, rpm: int, otpm: int | None):
        self.tpm, self.rpm, self.otpm = tpm, rpm, otpm
        self.window: deque[tuple[float, int, int]] = deque()
        self.tokens = self.out_tokens = 0
        self.t0 = time.monotonic()

    async def acquire(self, tokens: int, out_tokens: int) -> None:
        while True:
            now = time.monotonic()
            while self.window and now - self.window[0][0] > 60:
                _, t, o = self.window.popleft()
                self.tokens -= t
                self.out_tokens -= o
            f = min(1.0, 0.2 + 0.8 * (now - self.t0) / RAMP_SECONDS)
            if (self.tokens + tokens <= f * self.tpm and len(self.window) < f * self.rpm
                    and (self.otpm is None or self.out_tokens + out_tokens <= f * self.otpm)):
                self.window.append((now, tokens, out_tokens))
                self.tokens += tokens
                self.out_tokens += out_tokens
                return
            await asyncio.sleep(0.25)


def _text_of(content) -> str:
    return content if isinstance(content, str) else "".join(b.get("text", "") for b in content)


def _estimate_tokens(provider: str, body: dict) -> int:
    """Input tokens the provider counts against its limit (about 3.5 characters per token).
    OpenAI counts the whole prompt; Anthropic counts only uncached input, i.e. the
    pair once the system prompt is cached."""
    chars = sum(len(_text_of(m["content"])) for m in body["messages"])
    if provider == "openai":
        return int(chars / 3.5) + 400
    return int(chars / 3.5) + 50


def _ids_in(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l)["custom_id"] for l in path.read_text().splitlines() if l.strip()}


def _retry_after(e: Exception) -> float | None:
    wait = getattr(getattr(e, "response", None), "headers", {}).get("retry-after")
    try:
        return float(wait) if wait else None
    except ValueError:
        return None


class OpenAIClient:
    """chat.completions; errors sorted into retry / stop the run / fail this request."""

    def __init__(self):
        import openai
        self.sdk = openai
        self.client = openai.AsyncOpenAI(max_retries=0, timeout=120)

    async def send(self, body: dict):
        return await self.client.chat.completions.create(**body)

    def classify(self, e: Exception) -> tuple[str, str, str, float | None]:
        o = self.sdk
        code = str(getattr(e, "code", None) or getattr(e, "type", None) or type(e).__name__)
        msg = str(e)[:500]
        if isinstance(e, o.RateLimitError):
            if code in SB.TOKEN_ERRORS:
                return "stop", code, msg, None
            return "rate", code, msg, _retry_after(e)
        if isinstance(e, (o.APITimeoutError, o.APIConnectionError, o.InternalServerError)):
            return "retry", code, msg, None
        if isinstance(e, tuple(getattr(o, n) for n in ("AuthenticationError", "PermissionDeniedError")
                               if hasattr(o, n))):
            return "stop", code, msg, None
        if isinstance(e, o.APIStatusError):
            return "fail", code, msg, None
        raise e

    @staticmethod
    def usage(resp) -> dict:
        u = resp.usage
        if u is None:
            return {}
        pd = getattr(u, "prompt_tokens_details", None)
        cd = getattr(u, "completion_tokens_details", None)
        return {"in": u.prompt_tokens, "cached": getattr(pd, "cached_tokens", 0) or 0,
                "written": getattr(pd, "cache_write_tokens", 0) or 0, "out": u.completion_tokens,
                "reasoning": getattr(cd, "reasoning_tokens", 0) or 0}


class AnthropicClient:
    """messages.create with the cached system prompt; same error sorting."""

    # Request fields sent through extra_body, so an older SDK that does not know
    # them still passes them on to the API.
    EXTRA = ("output_config", "thinking", "fallbacks")

    def __init__(self):
        import anthropic
        self.sdk = anthropic
        # Credentials: ANTHROPIC_API_KEY (e.g. in .env) or an `ant auth login` profile.
        self.client = anthropic.AsyncAnthropic(max_retries=0, timeout=120)

    async def send(self, body: dict):
        params = {k: v for k, v in body.items() if k not in self.EXTRA}
        extra = {k: body[k] for k in self.EXTRA if k in body}
        opts = {"extra_body": extra} if extra else {}
        if "fallbacks" in body:
            opts["extra_headers"] = {"anthropic-beta": SB.FALLBACK_BETA}
        return await self.client.messages.create(**params, **opts)

    def classify(self, e: Exception) -> tuple[str, str, str, float | None]:
        a = self.sdk
        err = ((getattr(e, "body", None) or {}).get("error") or {}) if isinstance(getattr(e, "body", None), dict) else {}
        code = str((err.get("details") or {}).get("error_code") or err.get("type") or type(e).__name__)
        msg = str(err.get("message") or e)[:500]
        status = getattr(e, "status_code", None)
        if isinstance(e, a.RateLimitError):
            if code == "enforced_spend_limit_reached":           # monthly cap: no retry until next month
                return "stop", code, msg, None
            return "rate", code, msg, _retry_after(e)
        if isinstance(e, (a.APIConnectionError, a.InternalServerError)):   # incl. timeouts, 529 overloaded
            return "retry", code, msg, _retry_after(e)
        if isinstance(e, a.APIStatusError):
            if status in (401, 402, 403) or (status == 400 and (
                    "usage limits" in msg or "credit balance" in msg)):     # key, billing, spend limit
                return "stop", code, msg, None
            return "fail", code, msg, None
        raise e

    @staticmethod
    def usage(resp) -> dict:
        u = resp.usage
        read = getattr(u, "cache_read_input_tokens", 0) or 0
        written = getattr(u, "cache_creation_input_tokens", 0) or 0
        thought = any(getattr(b, "type", "") == "thinking" for b in resp.content)
        return {"in": u.input_tokens + read + written, "cached": read, "written": written,
                "out": u.output_tokens, "thought": int(thought)}


async def _run(out: Path, provider: str, model: str, tpm: int, rpm: int, otpm: int | None,
               concurrency: int) -> str:
    """Send every request of the run not yet in output.jsonl. Returns the final status."""
    done = _ids_in(out / "output.jsonl")
    total = sum(1 for _ in (out / "requests.jsonl").open())
    todo = total - len(done)
    limits = f"<= {tpm:,} input tokens/min, <= {rpm:,} requests/min"
    if otpm:
        limits += f", <= {otpm:,} output tokens/min"
    print(f"{len(done)} of {total} requests already answered; sending {todo} via {provider} "
          f"({limits}, {concurrency} in parallel)")
    if not todo:
        return "completed"

    def pending():
        with (out / "requests.jsonl").open() as f:
            for line in f:
                req = json.loads(line)
                if req["custom_id"] not in done:
                    yield req

    queue = pending()
    api = OpenAIClient() if provider == "openai" else AnthropicClient()
    limiter = RateLimiter(tpm, rpm, otpm)
    stop = asyncio.Event()
    stats = {"ok": 0, "err": 0, "retries": 0, "in": 0, "cached": 0, "written": 0,
             "out": 0, "reasoning": 0, "thought": 0}
    t0 = time.monotonic()
    out_f = (out / "output.jsonl").open("a", buffering=1)
    err_f = (out / "errors.jsonl").open("a", buffering=1)

    def fail(cid: str, code: str, msg: str) -> None:
        err_f.write(json.dumps({"custom_id": cid, "error": {"code": code, "message": msg}}) + "\n")
        stats["err"] += 1

    async def one(req: dict) -> None:
        cid, body = req["custom_id"], req["body"]
        est = _estimate_tokens(provider, body)
        tries = rate_tries = 0
        while not stop.is_set():
            avg_out = stats["out"] // stats["ok"] if stats["ok"] else 600
            await limiter.acquire(est, avg_out)
            try:
                resp = await api.send(body)
            except Exception as e:                       # classify re-raises anything unexpected
                kind, code, msg, wait = api.classify(e)
                if kind == "stop":                       # account problem: everything else would fail too
                    fail(cid, code, msg)
                    if not stop.is_set():
                        print(f"  {code}: stopping the run ({msg[:200]})")
                    stop.set()
                    return
                if kind == "fail":                       # e.g. 400: retrying will not help
                    fail(cid, code, msg)
                    return
                stats["retries"] += 1
                if kind == "rate":
                    rate_tries += 1
                    if rate_tries >= MAX_RATE_TRIES:
                        return fail(cid, code, msg)
                    delay = wait if wait is not None else min(60, 2 ** min(rate_tries, 6))
                else:
                    tries += 1
                    if tries >= MAX_TRIES:
                        return fail(cid, code, msg)
                    delay = wait if wait is not None else min(60, 2 ** tries)
                await asyncio.sleep(delay * (0.5 + random.random()))
                continue
            out_f.write(json.dumps({"custom_id": cid,
                                    "response": {"status_code": 200, "body": resp.model_dump()}},
                                   ensure_ascii=False) + "\n")
            for k, v in api.usage(resp).items():
                stats[k] += v
            stats["ok"] += 1
            return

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
        if model in PRICES:
            p_in, p_read, p_out = PRICES[model]
            cost = f"~${(plain * p_in + stats['cached'] * p_read + stats['written'] * 1.25 * p_in + stats['out'] * p_out) / 1e6:.2f}"
        else:
            cost = f"cost n/a ({model} not in PRICES)"
        share = lambda k, of: stats[k] / stats[of] if stats[of] else 0
        thinking = (f"{share('reasoning', 'out'):.0%} reasoning" if provider == "openai"
                    else f"thinking in {share('thought', 'ok'):.0%} of replies")
        print(f"  {n}/{todo} ({stats['err']} failed, {stats['retries']} retries) | "
              f"{rate:.0f} req/min, ETA {eta:.0f} min | {stats['in'] / 1e6:.1f}M in "
              f"({share('cached', 'in'):.0%} cache read, {share('written', 'in'):.0%} cache write), "
              f"{stats['out'] / 1e6:.2f}M out ({thinking}, {share('out', 'ok'):.0f}/reply) | {cost}")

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
    run = json.loads((out / "run.json").read_text())
    provider, model = run.get("provider", "openai"), run["model"]
    d = DEFAULTS[provider]
    tpm, rpm = args.tpm or d["tpm"], args.rpm or d["rpm"]
    otpm = args.otpm or d["otpm"]
    try:
        status = asyncio.run(_run(out, provider, model, tpm, rpm, otpm, args.concurrency))
    except KeyboardInterrupt:
        print(f"\ninterrupted; answers so far are saved. Continue with: "
              f"python scripts/run_sync.py resume {out.name}")
        return
    _finish(out, status)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rate = argparse.ArgumentParser(add_help=False)
    rate.add_argument("--tpm", type=int, help="input tokens per minute to stay under "
                      "(default 1.8M, 90%% of a 2M limit; Anthropic counts only uncached input)")
    rate.add_argument("--rpm", type=int, help="requests per minute to stay under "
                      "(default 4500 for openai, 3500 for anthropic)")
    rate.add_argument("--otpm", type=int, help="output tokens per minute to stay under "
                      "(default none for openai, 360K for anthropic)")
    rate.add_argument("--concurrency", type=int, default=64, help="requests in flight (default 64)")
    c = sub.add_parser("create", parents=[rate], help="build a run and send it")
    SB.add_create_args(c)
    c.add_argument("--provider", choices=list(SB.PROVIDER_MODELS), default="openai",
                   help="openai (default, gpt-6-luna) or anthropic (claude-haiku-5-5)")
    c.add_argument("--no-thinking", action="store_true",
                   help="anthropic only: turn thinking off (allowed at effort high or below)")
    r = sub.add_parser("resume", parents=[rate], help="continue an interrupted run")
    r.add_argument("run_id")
    f = sub.add_parser("finalize", help="stop a run for good and write its records")
    f.add_argument("run_id")
    args = ap.parse_args()

    if args.cmd == "create":
        if args.no_thinking and args.provider != "anthropic":
            ap.error("--no-thinking is for --provider anthropic")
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
