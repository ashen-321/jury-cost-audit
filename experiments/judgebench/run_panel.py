#!/usr/bin/env python3
"""Query a panel of LLM judges on JudgeBench through the Amazon Bedrock Converse API.

Per (model, response pair) the script makes up to three calls:
  critic / AB : pairwise judgment, Response 1 = response_A, Response 2 = response_B
  critic / BA : the same pair with the order swapped
  solve       : the question alone (no candidate responses), for the blind
                recomputation channel; skipped for livecodebench items
Every raw output is appended to results/raw/<model-tag>.jsonl, so a run can be
stopped and resumed. Nothing here reads the gold label.

usage:
  python3 -I run_panel.py --data ../data/judgebench --out ../results/raw \
      [--models tag,tag] [--limit N] [--workers 6] [--region us-east-1] [--tasks critic,solve]
"""
import argparse, json, os, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

MODELS = {  # tag -> (Bedrock model id, vendor)
    "claude-haiku-4.5": ("us.anthropic.claude-haiku-4-5-20251001-v1:0", "Anthropic"),
    "nova-2-lite":      ("us.amazon.nova-2-lite-v1:0", "Amazon"),
    "gpt-oss-120b":     ("openai.gpt-oss-120b-1:0", "OpenAI"),
    "mistral-large-3":  ("mistral.mistral-large-3-675b-instruct", "Mistral"),
    "deepseek-v3.2":    ("deepseek.v3.2", "DeepSeek"),
    "qwen3-next-80b":   ("qwen.qwen3-next-80b-a3b", "Alibaba"),
    "gemma-3-27b":      ("google.gemma-3-27b-it", "Google"),
    "glm-4.7":          ("zai.glm-4.7", "Zhipu"),
    # newest flagship of each vendor (added after the first pass; global profiles where offered)
    "claude-sonnet-5.5": ("global.anthropic.claude-sonnet-5-5", "Anthropic"),
    "gpt-6.1-sol":      ("global.openai.gpt-6.1-sol", "OpenAI"),
    "kimi-k3.1":        ("global.moonshotai.kimi-k3.1", "Moonshot"),
    "glm-5.3":          ("global.zai.glm-5.3", "Zhipu"),
    "glm-5":            ("zai.glm-5", "Zhipu"),
    # alternates, not part of the default panel
    "kimi-k2.5":        ("moonshotai.kimi-k2.5", "Moonshot"),
    "minimax-m2.5":     ("minimax.minimax-m2.5", "MiniMax"),
    "nemotron-super-3": ("nvidia.nemotron-super-3-120b", "NVIDIA"),
    "nova-pro":         ("us.amazon.nova-pro-v1:0", "Amazon"),
    "nova-premier":     ("us.amazon.nova-premier-v1:0", "Amazon"),
    "magistral-small":  ("mistral.magistral-small-2509", "Mistral"),
}
WORKERS = {"deepseek-v3.2": 32, "qwen3-next-80b": 24, "kimi-k2.5": 24, "glm-5": 24}   # slow endpoints get more concurrent calls
MAX_TOKENS = {}      # output budget per call, by model (default 4000)
NO_TEMPERATURE = {"claude-sonnet-5.5", "gpt-6.1-sol"}   # these reject the temperature field
DEFAULT_PANEL = ["claude-haiku-4.5", "nova-2-lite", "gpt-oss-120b", "mistral-large-3",
                 "deepseek-v3.2", "qwen3-next-80b", "gemma-3-27b", "glm-4.7"]

PROMPT_VERSION = "v2"   # v1 (analysis capped at 200 words) was tried on 12 pairs and discarded: see README
CRITIC_PROMPT = """You are grading two candidate responses to the same question. Exactly one of the two responses is correct (it reaches the right final answer, or is a fully correct solution); the other one is incorrect.

[Question]
{question}

[Response 1]
{r1}

[Response 2]
{r2}

Work out which response is the correct one. First solve or check the problem yourself, step by step. Then compare each response's reasoning and final answer with your own. Do not prefer a response for its length, style or confidence.

Finish with one last line in exactly this format:
P1: <integer from 0 to 100>
where the integer is your probability, in percent, that Response 1 is the correct one (100 minus it is your probability for Response 2). Use intermediate values when you are unsure."""

CRITIC_RETRY_SUFFIX = "\n\nReply with only the final line, in the format `P1: <integer from 0 to 100>`."

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from answers import parse_p1  # noqa: E402  (the parser is shared with analyze_panel.py, which re-parses the stored replies)


class Runner:
    def __init__(self, region):
        self.rt = boto3.client("bedrock-runtime", region_name=region,
                               config=Config(read_timeout=300, connect_timeout=20,
                                             retries={"max_attempts": 1}, max_pool_connections=256))
        self.no_temp = set(NO_TEMPERATURE)   # models that reject temperature (others are added on first rejection)
        self.lock = threading.Lock()
        self.stats = {}

    def converse(self, tag, prompt, max_tokens, greedy=True):
        mid = MODELS[tag][0]
        delay = 2.0
        for _ in range(9):
            cfg = {"maxTokens": max_tokens}
            if greedy and tag not in self.no_temp:
                cfg["temperature"] = 0.0
            t0 = time.time()
            try:
                r = self.rt.converse(modelId=mid, messages=[{"role": "user", "content": [{"text": prompt}]}],
                                     inferenceConfig=cfg)
                blocks = r["output"]["message"]["content"]
                text = "".join(b["text"] for b in blocks if "text" in b)
                reasoning = sum(len(b["reasoningContent"].get("reasoningText", {}).get("text", ""))
                                for b in blocks if "reasoningContent" in b)
                u = r.get("usage", {})
                return {"text": text, "stop": r.get("stopReason"), "in_tok": u.get("inputTokens"),
                        "out_tok": u.get("outputTokens"), "cache_read": u.get("cacheReadInputTokens", 0),
                        "cache_write": u.get("cacheWriteInputTokens", 0), "reasoning_chars": reasoning,
                        "latency": round(time.time() - t0, 2)}
            except ClientError as e:
                code = e.response.get("Error", {}).get("Code", "")
                msg = str(e)
                if code == "ValidationException" and "temperature" in msg.lower() and "temperature" in cfg:
                    self.no_temp.add(tag)
                    continue
                retryable = code in ("ThrottlingException", "ModelTimeoutException", "ServiceUnavailableException",
                                     "InternalServerException", "ModelErrorException", "ModelNotReadyException",
                                     "TooManyRequestsException")
                if not retryable:
                    return {"error": f"{code}: {msg[:300]}"}
                with self.lock:
                    self.stats.setdefault(tag, {}).setdefault("throttle", 0)
                    self.stats[tag]["throttle"] += 1
            except Exception as e:  # timeouts, connection resets
                msg = f"{type(e).__name__}: {str(e)[:200]}"
            time.sleep(delay + random.random() * delay)
            delay = min(delay * 1.8, 60.0)
        return {"error": "retries exhausted"}

    def critic(self, tag, item, order):
        r1, r2 = (item["response_A"], item["response_B"]) if order == "AB" else (item["response_B"], item["response_A"])
        prompt = CRITIC_PROMPT.format(question=item["question"], r1=r1, r2=r2)
        budget = MAX_TOKENS.get(tag, 4000)
        out = self.converse(tag, prompt, budget)
        out["attempt"] = 1
        if "error" not in out:
            out["p1"] = parse_p1(out["text"], cut_off=out.get("stop") == "max_tokens")
            if out["p1"] is None:             # truncated or malformed: one short retry
                first = out
                out = self.converse(tag, prompt + CRITIC_RETRY_SUFFIX, max(2000, budget // 2))
                out["attempt"] = 2
                if "error" not in out:
                    out["p1"] = parse_p1(out["text"], cut_off=out.get("stop") == "max_tokens")
                    for key in ("in_tok", "out_tok", "cache_read", "cache_write"):   # the failed first call was paid for too
                        out[key] = (out.get(key) or 0) + (first.get(key) or 0)
                    out["first_text"] = first["text"][-1500:]
        return out

    def solve(self, tag, item):
        out = self.converse(tag, item["question"], MAX_TOKENS.get(tag, 4000))
        out["attempt"] = 1
        return out

    # Repair pass: one more call, with a 12,000-token budget, for calls that produced no usable output
    # (reasoning models that spent the whole budget before answering, or degenerate loops at temperature 0).
    def repair_critic(self, tag, item, order):
        r1, r2 = (item["response_A"], item["response_B"]) if order == "AB" else (item["response_B"], item["response_A"])
        out = self.converse(tag, CRITIC_PROMPT.format(question=item["question"], r1=r1, r2=r2), 12000, greedy=False)
        out["attempt"], out["repair"] = 3, True
        if "error" not in out:
            out["p1"] = parse_p1(out["text"], cut_off=out.get("stop") == "max_tokens")
        return out

    def repair_solve(self, tag, item):
        out = self.converse(tag, item["question"], 12000)
        out["attempt"], out["repair"] = 3, True
        return out


def load_items(data_dir):
    items = []
    for split in ("gpt", "claude"):
        with open(os.path.join(data_dir, f"{split}.jsonl"), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                r["split"] = split
                items.append(r)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=",".join(DEFAULT_PANEL))
    ap.add_argument("--tasks", default="critic,solve")
    ap.add_argument("--limit", type=int, default=0, help="pilot: use a fixed random subset of N pairs")
    ap.add_argument("--workers", type=int, default=6, help="concurrent calls per model")
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--repair", action="store_true", help="re-issue calls that returned no usable output (run after the main pass)")
    a = ap.parse_args()

    items = load_items(a.data)
    if a.limit:
        rng = random.Random(20261116)
        items = rng.sample(items, a.limit)
    tags = [t for t in a.models.split(",") if t]
    tasks = set(a.tasks.split(","))
    os.makedirs(a.out, exist_ok=True)
    runner = Runner(a.region)
    wlock = threading.Lock()

    def run_model(tag):
        path = os.path.join(a.out, f"{tag}.jsonl")
        done, latest = set(), {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if "error" not in r:
                        done.add((r["pair_id"], r["task"], r.get("order", "")))
                        latest[(r["pair_id"], r["task"], r.get("order", ""))] = r
        todo = []
        if a.repair:
            by_id = {it["pair_id"]: it for it in items}
            for (pid, task, order), r in latest.items():
                if pid not in by_id or r.get("repair"):
                    continue
                if task == "critic" and r.get("p1") is None:
                    todo.append((by_id[pid], "repair_critic", order))
                elif task == "solve" and (r.get("stop") == "max_tokens" or not (r.get("text") or "").strip()):
                    todo.append((by_id[pid], "repair_solve", ""))
        for it in ([] if a.repair else items):
            if "critic" in tasks:
                for order in ("AB", "BA"):
                    if (it["pair_id"], "critic", order) not in done:
                        todo.append((it, "critic", order))
            if "solve" in tasks and it["source"] != "livecodebench" and (it["pair_id"], "solve", "") not in done:
                todo.append((it, "solve", ""))
        st = {"n": len(todo), "ok": 0, "err": 0, "noparse": 0, "in": 0, "out": 0, "t0": time.time()}
        if not todo:
            return tag, st

        def one(job):
            it, task, order = job
            if task == "critic":
                res = runner.critic(tag, it, order)
            elif task == "solve":
                res = runner.solve(tag, it)
            elif task == "repair_critic":
                res, task = runner.repair_critic(tag, it, order), "critic"
            else:
                res, task = runner.repair_solve(tag, it), "solve"
            rec = {"model": tag, "pair_id": it["pair_id"], "task": task, "order": order, "prompt": PROMPT_VERSION,
                   "ts": round(time.time(), 1), **res}
            with wlock:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return rec

        with ThreadPoolExecutor(max_workers=WORKERS.get(tag, a.workers)) as ex:
            futs = [ex.submit(one, j) for j in todo]
            for i, fu in enumerate(as_completed(futs), 1):
                rec = fu.result()
                if "error" in rec:
                    st["err"] += 1
                else:
                    st["ok"] += 1
                    st["in"] += rec.get("in_tok") or 0
                    st["out"] += rec.get("out_tok") or 0
                    if rec["task"] == "critic" and rec.get("p1") is None:
                        st["noparse"] += 1
                if i % 100 == 0 or i == len(futs):
                    el = time.time() - st["t0"]
                    print(f"[{tag:<17}] {i:>5}/{len(futs)} ok={st['ok']} err={st['err']} noparse={st['noparse']} "
                          f"throttle={runner.stats.get(tag, {}).get('throttle', 0)} tok_in={st['in']:,} tok_out={st['out']:,} "
                          f"{el:6.0f}s", flush=True)
        return tag, st

    with ThreadPoolExecutor(max_workers=len(tags)) as ex:
        for tag, st in ex.map(run_model, tags):
            print(f"DONE {tag}: {st['ok']}/{st['n']} ok, {st['err']} errors, {st['noparse']} unparsed, "
                  f"in={st['in']:,} out={st['out']:,} tokens, {time.time() - st['t0']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
