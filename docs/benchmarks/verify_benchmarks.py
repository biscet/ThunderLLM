#!/usr/bin/env python3
"""Check archived pairs and recompute reported numbers. Usage: python3 verify_benchmarks.py RESULTS.json"""
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path


def check(ok, message):
    if not ok:
        raise ValueError(message)


def summarize(rows):
    n = len(rows)
    tokens = sum(r["tokens"] for r in rows)
    sides = [[r[name] for r in rows] for name in ("stock", "optimized")]
    times = [sum(x["decode_us"] for x in side) for side in sides]
    result = dict(pairs=n, tokens=tokens, faster=sum(a["decode_us"] > b["decode_us"] for a, b in zip(*sides)),
                  decode_ms=[v / 1000 for v in times],
                  decode_tok_s=[round((tokens - n) * 1e6 / v, 3) for v in times],
                  speedup_pct=round(100 * (times[0] / times[1] - 1), 3))
    if "draft" in sides[0][0]:
        def totals(key):
            return [sum(x[key] for x in side) for side in sides]

        def percentages(a, b):
            return [round(100 * x / y, 4) for x, y in zip(a, b)]

        for key in ("checks", "accepted", "draft", "first", "first_two", "all_three",
                    "before_accepted", "before_draft", "after_accepted", "after_draft"):
            result[key] = totals(key)
        for part in ("", "before_", "after_"):
            result[part + "acceptance_pct"] = percentages(result[part + "accepted"], result[part + "draft"])
        result["higher_acceptance"] = sum(b["accepted"] * a["draft"] > a["accepted"] * b["draft"]
                                          for a, b in zip(*sides))
        result["all_three_pct"] = percentages(result["all_three"], result["checks"])
        result["http_tok_s"] = [round(tokens * 1e6 / v, 3) for v in totals("http_us")]
    return result


def bootstrap(rows):
    rng = random.Random(1220)
    times = []
    rates = []
    for _ in range(10000):
        sample = rng.choices(rows, k=len(rows))
        stock, tuned = [[r[name] for r in sample] for name in ("stock", "optimized")]
        a, b = [sum(s["decode_us"] for s in side) for side in (stock, tuned)]
        times.append(100 * (a / b - 1))
        if "draft" in stock[0]:
            a, b = [sum(s["accepted"] for s in side) / sum(s["draft"] for s in side)
                    for side in (stock, tuned)]
            rates.append(100 * (b - a))

    def bounds(values):
        values.sort()
        return [round(values[i], 3) for i in (250, 9750)]

    interval = {"speedup_pct": bounds(times)}
    if rates:
        interval["acceptance_pp"] = bounds(rates)
    return interval


def compute(data):
    rows = data["pairs"]
    for i, row in enumerate(rows, 1):
        a, b = row["stock"], row["optimized"]
        check(a["outcome"] == b["outcome"] and len(bytes.fromhex(a["outcome"])) == 32,
              f"Outcome mismatch in pair {i}")
        for x in (a, b):
            check(row["tokens"] > 1 and x["decode_us"] > 0, f"Bad timing in pair {i}")
            if "draft" in x:
                check(x["draft"] == 3 * x["checks"] and
                      x["checks"] >= x["first"] >= x["first_two"] >= x["all_three"] >= 0 and
                      x["accepted"] == x["first"] + x["first_two"] + x["all_three"],
                      f"Bad counters in pair {i}")
    report = dict(matched_pairs=len(rows), distinct_requests=len({r["request"] for r in rows}),
                  generated_tokens_per_side=sum(r["tokens"] for r in rows),
                  by_api=dict(Counter(r["api"] for r in rows)),
                  stop_reasons=dict(Counter(r["finish"] for r in rows)),
                  longest_recorded_input=max(r.get("prompt_tokens", 0) for r in rows))
    report["suites"] = {name: summarize([r for r in rows if r["suite"] == name]) for name in data["suites"]}
    check(sum(v["pairs"] for v in report["suites"].values()) == len(rows), "Unlisted suite")
    primary = [r for r in rows if r["suite"] == "full"]
    report["full_paired_ci95"] = bootstrap(primary)
    if "category" in primary[0]:
        report["by_category"] = {c: summarize([r for r in primary if r["category"] == c])
                                 for c in sorted({r["category"] for r in primary})}
        report["eos_subset"] = summarize([r for r in primary if r["finish"] == "eos"])
    if "monitor" in data:
        report["monitor_medians"] = {name: [[statistics.median(c) for c in zip(*side)] for side in values]
                                     for name, values in data["monitor"]["samples"].items()}
    return report


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for path in sys.argv[1:]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        report = compute(data)
        check(report == data["summary"], "Summary differs from the records")
        print(f'{Path(path).name} | {report["matched_pairs"]} matched pairs | {report["generated_tokens_per_side"]:,} tokens per side')
        for group in ("suites", "by_category"):
            for name, result in report.get(group, {}).items():
                a, b = result["decode_tok_s"]
                print(f'{name:16} {result["pairs"]:3} pairs  {a:7.3f} -> {b:7.3f} tok/s  {result["speedup_pct"]:+.3f}%')
