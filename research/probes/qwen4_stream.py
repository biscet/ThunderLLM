"""Measure streamed OpenAI chat on a dedicated single-slot test server."""

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path
from statistics import median

PROMPTS = [
    "Объясни по-русски, как устроена очередь событий в JavaScript. Приведи три примера и разбор каждого. Около 400 слов.",
    "Write an annotated Python implementation of binary search with test cases. Explain the loop invariant and complexity.",
    "Предложи подробный план проверки мобильного приложения на доступность. Раздели его на десять этапов с примерами.",
    "Describe in detail how a simple database index works and when it is useful. Give three examples in about 450 words.",
]


def digest(item):
    return hashlib.sha256(json.dumps(item, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def request(url, messages, temp, case, follow):
    params = {
        "messages": messages,
        "max_tokens": 64 if follow else 192,
        "seed": 6000 + case,
        "temperature": temp,
        "cache_prompt": follow,
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    call = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        json.dumps(params).encode(),
        {"Content-Type": "application/json"},
    )
    first = None
    output = []
    reasoning = []
    finish = None
    usage = None
    timing = None
    done = False
    start = time.monotonic()
    with urllib.request.urlopen(call, timeout=45) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            value = line[5:].strip()
            if value == b"[DONE]":
                done = True
                break
            chunk = json.loads(value)
            usage = chunk.get("usage") or usage
            timing = chunk.get("timings") or timing
            for choice in chunk["choices"]:
                delta = choice.get("delta", {})
                if delta.get("tool_calls"):
                    raise ValueError("Unexpected tool call")
                if delta.get("content"):
                    if first is None:
                        first = time.monotonic() - start
                    output.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                finish = choice.get("finish_reason") or finish
    elapsed = time.monotonic() - start
    if not (first and output and finish and done and timing and usage):
        raise ValueError(f"Incomplete stream for case {case}, T={temp}")
    if usage["completion_tokens"] != timing["predicted_n"]:
        raise ValueError("Inconsistent completion length")
    text = "".join(output)
    result = {
        "case": case,
        "temp": temp,
        "follow": follow,
        "prompt": digest(params),
        "response": digest([text, "".join(reasoning), finish]),
        "finish": finish,
        "count": usage["completion_tokens"],
        "input": usage["prompt_tokens"],
        "cache": timing["cache_n"],
        "tok_s": round(timing["predicted_per_second"], 5),
        "first_ms": round(first * 1000, 3),
        "elapsed_ms": round(elapsed * 1000, 3),
    }
    return result, text


def run(url, path):
    with urllib.request.urlopen(url.rstrip("/") + "/slots", timeout=10) as response:
        slots = json.load(response)
    if len(slots) != 1 or slots[0]["is_processing"]:
        raise ValueError("Use an idle server with one slot")
    with path.open("x") as stream:
        for case, q in enumerate(PROMPTS):
            for temp in (0.0, 0.65):
                messages = [{"role": "user", "content": q}]
                for follow in [False, True] if case == 1 else [False]:
                    data, text = request(url, messages, temp, case, follow)
                    print(json.dumps(data), file=stream, flush=True)
                    print(case, temp, follow, data["count"], data["tok_s"], data["response"][:12], flush=True)
                    messages.extend(
                        [
                            {"role": "assistant", "content": text},
                            {
                                "role": "user",
                                "content": "What is the worst-case time complexity? Answer in one sentence.",
                            },
                        ]
                    )


def compare(paths):
    a, b = ([json.loads(s) for s in path.read_text().splitlines()] for path in paths)
    if len(a) != len(b) or len(a) != 10:
        raise ValueError("Expected ten matched chat requests")
    for x, y in zip(a, b):
        for k in ("case", "temp", "follow", "prompt", "response", "finish", "count", "input", "cache"):
            if x[k] != y[k]:
                raise ValueError(f"Mismatch for {x['case']} at {x['temp']} in {k}")
    print(f"Matched {len(a)} streams including two follow-ups")
    for temp in (0.0, 0.65):
        for key in ("tok_s", "first_ms", "elapsed_ms"):
            values = [median(r[key] for r in run if r["temp"] == temp and not r["follow"]) for run in (a, b)]
            print(temp, key, *(round(v, 2) for v in values))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url", default="http://127.0.0.1:19847/")
    actions = cli.add_mutually_exclusive_group(required=True)
    actions.add_argument("--save", type=Path)
    actions.add_argument("--compare", nargs=2, type=Path, metavar=("BASE", "PATCH"))
    args = cli.parse_args()
    if args.save:
        run(args.url, args.save)
    else:
        compare(args.compare)
