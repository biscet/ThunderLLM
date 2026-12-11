#!/usr/bin/env python3
"""Measure greedy generation at populated Qwen4 context depths on a dedicated local llama-server.

Start the server with one slot, enough context for the prompt plus output, and
context shift disabled. Snapshots require --slot-save-path and native MTP
state support. Use a dedicated empty directory for create, since it writes
DEPTH-TAIL.bin. Use reuse only with matching model, cache format,
and draft settings. Snapshot prompt rates cover the newly evaluated tail.
"""

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import sys
import urllib.request

KEY = "MERIDIAN-7429"
START = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
END = "<|im_end|>\n<|im_start|>assistant\n<think></think>"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def report(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def digest(tokens):
    # Match the original benchmark's decimal token list, including spaces.
    return hashlib.sha256(json.dumps(tokens).encode("ascii")).hexdigest()


def endpoint(value):
    match = re.fullmatch(r"(?:http://)?(?:localhost|127\.0\.0\.1):([0-9]{1,5})/?", value)
    if not match or not 0 < int(match[1]) <= 65535:
        raise argparse.ArgumentTypeError("expected localhost:PORT or 127.0.0.1:PORT")
    return f"http://127.0.0.1:{int(match[1])}"


class Server:
    def __init__(self, url):
        self.url = url
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(self, path, **body):
        req = urllib.request.Request(self.url + "/" + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with self.http.open(req, timeout=14400) as response:
            return json.load(response)

    def tokenize(self, text):
        ids = self.post("tokenize", content=text, add_special=False, parse_special=True)["tokens"]
        require(ids and all(type(i) is int for i in ids), "invalid tokenization")
        return ids

    def complete(self, ids, count, cache, expected_cache=None):
        r = self.post("completion", prompt=ids, cache_prompt=cache, id_slot=0, n_predict=count,
                      ignore_eos=True, temperature=0.0, seed=123, return_tokens=True, stream=False)
        t = r["timings"]
        require(not r["truncated"], "context truncated")
        require(t["prompt_n"] > 0 and t["cache_n"] >= 0 and t["prompt_n"] + t["cache_n"] == len(ids),
                "incomplete prompt")
        if expected_cache is not None:
            require(t["cache_n"] == expected_cache, f"expected {expected_cache} cached, got {t['cache_n']}")
        require(t["predicted_n"] == len(r["tokens"]) == count, "incomplete generation")
        require(all(type(i) is int for i in r["tokens"]), "invalid generated token IDs")
        return r

    def snapshot(self, action, depth, tail):
        name = f"{depth}-{tail}.bin"
        r = self.post("slots/0?action=" + action, filename=name)
        require(r["id_slot"] == 0 and r["filename"] == name, "wrong snapshot")
        count, size = ("n_saved", "n_written") if action == "save" else ("n_restored", "n_read")
        require(r[count] == depth - tail and r[size] > 0, f"incomplete {action}")
        report(event=action, depth=depth, count=r[count], size_bytes=r[size])
        return r[size]


def prompt_parts(tokenize, task):
    prefix = tokenize(START + f"These are field observations. The audit key is {KEY}.\n")
    rng = random.Random(127)
    records = tokenize("".join(
        "Station %04d reports %s winds, %s skies and a pressure of %d hPa.\n" % (
            i, rng.choice(["east", "west", "north", "south"]),
            rng.choice(["clear", "cloudy", "grey"]), rng.randrange(970, 1030))
        for i in range(1409)))
    suffix = tokenize("\nEnd of observations. Repeat the audit key above, then list the integers "
                      "from 1 to 100 separated by commas." + END)
    if task == "prose":
        suffix = tokenize("\nEnd of observations. Repeat the audit key. Then explain how wind and pressure "
                          "interact in a storm, in simple terms for a teenager. Write about 300 words." + END)
    return prefix, records, suffix


def run(args, server):
    warm = server.tokenize(START + "What is 19 + 23? Reply with the integer only." + END)
    r = server.post("completion", prompt=warm, n_predict=16, cache_prompt=False, id_slot=0,
                    temperature=0.0, seed=123, return_tokens=True)
    require(r["content"].strip() == "42", "unexpected warmup answer")
    report(event="warm", hash=digest(r["tokens"]), answer_ok=bool(re.search(r"\b42\b", r["content"])))

    prefix, records, suffix = prompt_parts(server.tokenize, args.task)
    snap = args.snapshot != "none"
    all_ok = True
    for depth in args.depths:
        require(depth >= len(prefix) + len(suffix), "depth too small for the key and question")
        ids = (prefix + records * (depth // len(records) + 1))[:depth - len(suffix)] + suffix
        require(len(ids) == depth, "incorrect prompt length")
        report(event="prompt", depth=depth, prompt_hash=digest(ids), snapshot=args.snapshot)
        size = None
        if args.snapshot == "create":
            r = server.complete(ids[:-args.tail], 1, True)
            t = r["timings"]
            report(event="fill", depth=depth, cache_n=t["cache_n"], prompt_n=t["prompt_n"],
                   prompt_ms=t["prompt_ms"])
            size = server.snapshot("save", depth, args.tail)

        rows = []
        for rep in range(args.reps):
            if snap:
                restored = server.snapshot("restore", depth, args.tail)
                require(size is None or size == restored, "snapshot byte count changed")
                size = restored
            r = server.complete(ids, args.predict, snap, depth - args.tail if snap else 0)
            t = r["timings"]
            draft, accepted = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
            require(0 <= accepted <= draft and (draft > 0) == args.mtp, "unexpected draft activity")
            if draft:
                require("draft_n_accepted" in t, "missing draft acceptance count")
            pp, tg = t["prompt_per_second"], t["predicted_per_second"]
            require(all(math.isfinite(x) and x > 0 for x in (pp, tg)), "invalid timings")
            row = dict(depth=depth, rep=rep, cache_n=t["cache_n"], prompt_n=t["prompt_n"],
                       predicted_n=t["predicted_n"], prompt_tps=pp, decode_tps=tg, draft_n=draft,
                       draft_n_accepted=accepted, hash=digest(r["tokens"]),
                       key_ok=bool(re.search(r"\b" + KEY + r"\b", r["content"])))
            rows.append(row)
            report(event="turn", **row)
        key_ok = all(row["key_ok"] for row in rows)
        repeatable = len({row["hash"] for row in rows}) == 1
        report(event="summary", depth=depth, reps=len(rows), key_ok=key_ok, repeatable=repeatable,
               median_prompt_tps=statistics.median(row["prompt_tps"] for row in rows),
               median_decode_tps=statistics.median(row["decode_tps"] for row in rows),
               draft_n=sum(row["draft_n"] for row in rows),
               draft_n_accepted=sum(row["draft_n_accepted"] for row in rows))
        all_ok &= key_ok and repeatable
    require(all_ok, "audit key missing or generated token hashes differ across repetitions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=endpoint, default="localhost:8080")
    parser.add_argument("--snapshot", choices=("none", "create", "reuse"), default="none",
                        help="none evaluates the full prompt on every repetition")
    parser.add_argument("--task", choices=("count", "prose"), default="count")
    parser.add_argument("--depths", nargs="+", type=int, default=[8192, 131072, 262144])
    parser.add_argument("--tail", type=int, default=4096)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--predict", type=int, default=160)
    parser.add_argument("--no-mtp", dest="mtp", action="store_false", help="require zero draft tokens")
    args = parser.parse_args()
    if min(args.depths + [args.tail, args.predict, args.reps]) <= 0:
        parser.error("all counts must be positive")
    if len(set(args.depths)) != len(args.depths):
        parser.error("duplicate depths")
    if args.snapshot != "none" and args.tail >= min(args.depths):
        parser.error("every depth must exceed the snapshot tail")
    run(args, Server(args.server))


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError) as error:
        sys.exit(str(error))
