"""Replay a fixed, synthetic Qwen4 suite against a single-slot llama-server."""

import argparse
import hashlib
import json
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("label")
parser.add_argument(
    "suite", nargs="+", help="warm, short, quality, guards, images, crossing, or an exact token depth"
)
parser.add_argument("--url", default="http://127.0.0.1:19847/")
parser.add_argument("--reps", type=int, default=3)
parser.add_argument("--budget", type=int, default=256)
parser.add_argument("--out", type=Path, default=Path("results"))
parser.add_argument("--temp", type=float, nargs="+", default=[0.0, 0.65])
parser.add_argument("--reuse", action="store_true", help="Restore an existing prefix created by this suite")
parser.add_argument("--prefix", default="replay", help="Prefix for the synthetic slot files on the server")
args = parser.parse_args()
if not __debug__:
    parser.error("Run without -O so validation is enabled")
if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in (args.label, args.prefix)):
    parser.error("Use letters, digits, underscores or hyphens in labels and snapshot prefixes")
if args.reps <= 0 or args.budget < 1:
    parser.error("Both the repetition count and token budget must be positive")
args.out.mkdir(parents=True, exist_ok=True)
output = args.out / (args.label + ".jsonl")
if output.exists():
    parser.error(f"Choose a fresh label. {output} already exists")


def api(path, **body):
    request = urllib.request.Request(
        args.url.rstrip("/") + "/" + path,
        json.dumps(body).encode() if body else None,
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            return json.load(response)
    except urllib.error.HTTPError as ex:
        print(ex.read()[:512])
        raise


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def tok(text):
    return api("tokenize", content=text, add_special=False, parse_special=True)["tokens"]


def record(group, case, temp, rep, r, ids, result, start, **other):
    stats = r["timings"]
    tokens = result["tokens"]
    assert tokens and len(tokens) == stats["predicted_n"]
    assert all(type(t) is int for t in tokens)
    row = dict(
        group=group,
        case=case,
        temp=temp,
        rep=rep,
        label=args.label,
        prompt=digest(ids),
        output=digest(result),
        tokens=tokens,
        timing=stats,
        start=start,
        end=time.time(),
        **other,
    )
    with output.open("a") as f:
        print(json.dumps(row), file=f)
    print(
        group,
        case,
        temp,
        rep,
        len(tokens),
        round(stats["predicted_per_second"], 2),
        stats.get("draft_n_accepted"),
        stats.get("draft_n"),
        row["output"][:10],
        other.get("correct", ""),
        flush=True,
    )


def complete(group, case, ids, temp, rep, n, cache=0, force=True, **sampling):
    start = time.time()
    r = api(
        "completion",
        prompt=ids,
        n_predict=n,
        cache_prompt=cache > 0,
        seed=2311 + rep,
        id_slot=0,
        ignore_eos=False,
        temperature=temp,
        return_tokens=True,
        stream=False,
        **sampling,
    )
    stats = r["timings"]
    assert not r["truncated"] and len(ids) == stats["cache_n"] + stats["prompt_n"], stats
    assert stats["cache_n"] == cache and (not force or stats["predicted_n"] == n), stats
    result = {
        k: r.get(k) for k in ("tokens", "content", "stop_type", "stopping_word", "completion_probabilities")
    }
    extra = {}
    if case == "recall":
        extra["correct"] = re.findall(r"[A-Z]+-[0-9]+", result["content"]) == [
            "MERIDIAN-7429",
            "COBALT-3158",
            "LINEN-6842",
        ]
    record(group, case, temp, rep, r, ids, result, start, **extra)


def question(body):
    return tok(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
        + body
        + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )


questions = [
    "Explain tides, spring tides and neap tides to a teenager in about 450 words. Give examples.",
    "Напиши на русском около 450 слов о том, как образуются облака, и объясни роль конденсации.",
    "Write a Python LRU cache with type hints, docstrings, tests and a short explanation. Use only the standard library.",
    "Describe in detail how a bicycle transmission works. Include a numerical example. Write 400 words.",
    "Составь подробный план переезда книжного магазина на 30 дней. Дай каждому дню название и список действий.",
    "Implement merge sort and a test suite in TypeScript. Explain its complexity and stability.",
]


def short(warm=False):
    for rep in range(1 if warm else args.reps):
        for temp in args.temp:
            case = rep % len(questions)
            complete(
                "warm" if warm else "short",
                str(case),
                question(questions[case]),
                temp,
                rep,
                64 if warm else args.budget,
                top_k=20,
                top_p=0.9,
                min_p=0.05,
                repeat_penalty=1.0,
            )


def guards():
    cases = [{"top_k": k} for k in (0, 1, 2, 40, 63, 64, 80)]
    cases += [
        {"repeat_penalty": 1.12},
        {"frequency_penalty": 0.1},
        {"presence_penalty": 0.15},
        {"logit_bias": [[10, -100.0]]},
        {"n_probs": 3},
        {"grammar": "root ::= [0-9]+"},
    ]
    for i, config in enumerate(cases):
        complete("guards", str(i), question(questions[i % 3]), 0.65, i, 48, force=False, **config)


def quality():
    import ast

    tool = {
        "type": "function",
        "function": {
            "name": "lookup_station",
            "description": "Look up a station.",
            "parameters": {
                "type": "object",
                "properties": {"station_id": {"type": "integer"}},
                "required": ["station_id"],
            },
        },
    }
    tests = {
        "ru": "Из 21, 22, 23, 24, 25 выпиши числа, которые делятся на 3. Ответь только JSON-массивом.",
        "en": "Start with 24 apples. Sell 12, then receive 3. How many apples are there now? Reply with the number only.",
        "code": "Write a one-line Python function named square that returns its argument squared. No explanation.",
        "tool": "Call lookup_station with station_id 73 exactly once. Do not write any prose.",
        "followup": "What temperature in Celsius did the station return? Reply with just the number. Do not call tools again.",
        "reason": "Calculate 10003 minus 5732. Respond with the number alone.",
    }
    for case, q in tests.items():
        messages = [{"role": "system", "content": "Use a tool only if explicitly asked."}]
        if case == "followup":
            messages += [
                {"role": "user", "content": tests["tool"]},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_s",
                            "type": "function",
                            "function": {"name": "lookup_station", "arguments": '{"station_id":73}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_s", "content": '{"temperature_celsius":17}'},
            ]
        messages.append({"role": "user", "content": q})
        params = {
            "messages": messages,
            "chat_template_kwargs": {
                "enable_thinking": case == "reason",
                "reasoning_effort": "low" if case == "reason" else "off",
            },
        }
        if case in ("tool", "followup"):
            params["tools"] = [tool]
        for temp in args.temp:
            start = time.time()
            r = api(
                "v1/chat/completions",
                **params,
                seed=424242,
                id_slot=0,
                cache_prompt=False,
                top_k=20,
                temperature=temp,
                max_tokens=512 if case == "reason" else 128,
                stream=False,
                return_tokens=True,
                verbose=True,
            )
            c = r["choices"][0]
            m = c["message"]
            calls = [x["function"] for x in m.get("tool_calls", [])]
            text = (m.get("content") or "").strip()
            ok = False
            try:
                if case == "tool":
                    ok = (
                        c["finish_reason"] == "tool_calls"
                        and not text
                        and len(calls) == 1
                        and calls[0]["name"] == "lookup_station"
                        and json.loads(calls[0]["arguments"]) == {"station_id": 73}
                    )
                elif case == "code":
                    tree = ast.parse(re.sub(r"```(?:python|py)?", "", text).strip())
                    fn = tree.body[0]
                    var = fn.args.args[0].arg
                    ok = (
                        len(tree.body) == 1
                        and fn.name == "square"
                        and len(fn.args.args) == 1
                        and not fn.decorator_list
                        and len(fn.body) == 1
                        and ast.unparse(fn.body[0]) in [f"return {var} * {var}", f"return {var} ** 2"]
                    )
                elif case == "ru":
                    ok = json.loads(text) == [21, 24]
                else:
                    ok = text.rstrip(".") == {"en": "15", "followup": "17", "reason": "4271"}[case]
            except (ValueError, TypeError, SyntaxError, KeyError, AttributeError, IndexError):
                pass
            ok = ok and c["finish_reason"] != "length" and (case == "tool" or not calls)
            result = {
                "text": text,
                "calls": calls,
                "reasoning": m.get("reasoning_content"),
                "finish": c["finish_reason"],
                "tokens": r["__verbose"]["tokens"],
                "stop": r["__verbose"]["stop_type"],
            }
            record("quality", case, temp, 0, r, params, result, start, correct=ok, answer=text, calls=calls)


def long(depth):
    if depth < 4096:
        parser.error("Long context cases require at least 4096 tokens")
    tail = 1024
    rng = random.Random(127)
    intro = tok(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHere are observations. The audit key is MERIDIAN-7429.\n"
    )
    rec = tok(
        "".join(
            "Station {:04d} reports {} winds, {} skies and a pressure of {} hPa.\n".format(
                i,
                rng.choice(["east", "west", "north", "south"]),
                rng.choice(["clear", "cloudy", "grey"]),
                rng.randrange(970, 1030),
            )
            for i in range(1409)
        )
    )
    seq = (intro + rec * (depth // len(rec) + 2))[:depth]
    for pos, key in [(depth // 2, "COBALT-3158"), (depth - 1500, "LINEN-6842")]:
        tag = tok("\nThe supplementary code is " + key + ".\n")
        seq[pos : pos + len(tag)] = tag
    prefix = seq[:-tail]
    filename = args.prefix + "-" + str(depth) + "-" + digest(prefix)[:12] + ".bin"

    def snapshot(action):
        r = api("slots/0?action=" + action, filename=filename)
        assert r["n_saved" if action == "save" else "n_restored"] == len(prefix), r

    if not args.reuse:
        complete(str(depth), "fill", prefix, 0.0, 0, 1)
        snapshot("save")

    def run(case, q, temp, rep, n):
        ask = tok("\nEnd of observations. " + q + "<|im_end|>\n<|im_start|>assistant\n<think></think>")
        assert 0 < len(ask) < tail
        ids = seq[: -len(ask)] + ask
        assert len(ids) == depth
        snapshot("restore")
        complete(
            str(depth),
            case,
            ids,
            temp,
            rep,
            n,
            len(prefix),
            case != "recall",
            top_k=20,
            top_p=0.9,
            min_p=0.05,
            repeat_penalty=1.0,
        )

    run(
        "recall",
        "List the audit key followed by both supplementary codes, in their original order. Give only the three values separated by commas.",
        0.0,
        0,
        80,
    )
    for rep in range(args.reps):
        for temp in args.temp:
            run(
                "prose",
                "Repeat the audit key. Then explain how wind and pressure interact in a storm, in simple English for a teenager. Write about 400 words.",
                temp,
                rep,
                args.budget,
            )


def crossing():
    # Cross the 2048-token indexer budget while reusing decode graphs of several sizes.
    corpus = tok("A bicycle wheel has a hub, spokes, a rim and a tire. " * 480)
    for rep, depth in enumerate([1900, 2047, 2050, 4096]):
        end = question(questions[rep])
        ids = corpus[: depth - len(end)] + end
        assert len(ids) == depth
        for temp in args.temp:
            complete(
                "boundary",
                str(depth),
                ids,
                temp,
                rep,
                224,
                top_k=20,
                top_p=0.9,
                min_p=0.05,
                repeat_penalty=1.0,
            )


def images():
    import base64
    import struct
    import zlib

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    edge = 336
    header = struct.pack(">2I5B", edge, edge, 8, 2, 0, 0, 0)
    pixels = (b"\x00" + b"\xe0\x20\x20" * (edge // 2) + b"\x10\x20\xee" * (edge // 2)) * edge
    data = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(pixels))
        + chunk(b"IEND", b"")
    )
    url = "data:image/png;base64," + base64.b64encode(data).decode()
    for rep, count in enumerate([1, 2]):
        content = [{"type": "image_url", "image_url": {"url": url}} for _ in range(count)]
        content.append(
            {"type": "text", "text": "Name the two colors of the first image, left to right. Use two words."}
        )
        params = {
            "messages": [{"role": "user", "content": content}],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for temp in args.temp:
            start = time.time()
            r = api(
                "v1/chat/completions",
                **params,
                seed=424242,
                id_slot=0,
                cache_prompt=False,
                top_k=20,
                temperature=temp,
                max_tokens=96,
                stream=False,
                return_tokens=True,
                verbose=True,
            )
            c = r["choices"][0]
            text = (c["message"].get("content") or "").strip()
            result = {
                "text": text,
                "finish": c["finish_reason"],
                "tokens": r["__verbose"]["tokens"],
                "stop": r["__verbose"]["stop_type"],
            }
            lower = text.lower()
            record(
                "vision",
                str(count),
                temp,
                rep,
                r,
                params,
                result,
                start,
                correct=0 <= lower.find("red") < lower.find("blue"),
                answer=text,
            )


if __name__ == "__main__":
    slots = api("slots")
    if len(slots) != 1 or slots[0]["is_processing"]:
        parser.error("Use an idle isolated server with one slot")
    if any(s.isdigit() and int(s) + max(80, args.budget) > slots[0]["n_ctx"] for s in args.suite):
        parser.error("Context too small for the requested depth and generation budget")
    for suite in args.suite:
        if suite in ("short", "warm"):
            short(suite == "warm")
        elif suite == "guards":
            guards()
        elif suite == "crossing":
            crossing()
        elif suite == "images":
            images()
        elif suite == "quality":
            quality()
        elif suite.isdigit():
            long(int(suite))
        else:
            parser.error(f"Unknown suite {suite}")
