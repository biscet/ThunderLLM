"""Require matching prompts, generated tokens and response metadata before reporting speed."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def load(paths):
    rows = {}
    for path in paths:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["group"] == "warm" or row["case"] == "fill":
                    continue
                key = (row["group"], row["case"], row["temp"], row["rep"])
                if key in rows:
                    raise ValueError(f"{path} duplicates {key}")
                if not row["tokens"] or len(row["tokens"]) != row["timing"]["predicted_n"]:
                    raise ValueError(f"Incomplete output for {key}")
                rows[key] = row
    if not rows:
        raise ValueError("No measured requests")
    return rows


def metrics(row, name):
    timing = row["timing"]
    rate = timing["predicted_per_second"]
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("Invalid decode rate")
    return {
        f"{name}_tok_s": round(rate, 5),
        f"{name}_prompt_ms": timing["prompt_ms"],
        f"{name}_wall_ms": round(1000 * (row["end"] - row["start"]), 3),
        f"{name}_drafted": timing.get("draft_n", 0),
        f"{name}_accepted": timing.get("draft_n_accepted", 0),
    }


def pairs(control, candidate):
    missing = control.keys() ^ candidate.keys()
    if missing:
        raise ValueError(f"Unpaired measurements {sorted(missing)}")
    for key, a in control.items():
        b = candidate[key]
        for field in ("prompt", "tokens", "output", "correct"):
            if a.get(field) != b.get(field) or (field != "correct" and field not in a):
                raise ValueError(f"Mismatch in {field} for {key}")
        for field in ("prompt_n", "cache_n"):
            if a["timing"][field] != b["timing"][field]:
                raise ValueError(f"Unequal {field} for {key}")
        group, case, temp, rep = key
        yield {
            "group": group,
            "case": case,
            "temp": temp,
            "rep": rep,
            "prompt_n": a["timing"]["prompt_n"],
            "cache_n": a["timing"]["cache_n"],
            "generated": len(a["tokens"]),
            "correct": a.get("correct", ""),
            **metrics(a, "base"),
            **metrics(b, "patch"),
            "prompt_sha256": a["prompt"],
            "tokens_sha256": hashlib.sha256(
                json.dumps(a["tokens"], separators=(",", ":")).encode()
            ).hexdigest(),
            "response_sha256": a["output"],
        }


def describe(rows):
    groups = defaultdict(list)
    graded = [row["correct"] for row in rows if row["correct"] != ""]
    print(f"Matched {len(rows)} responses, {sum(row['generated'] for row in rows)} token IDs")
    if graded:
        print(f"Identical task scores {sum(graded)}/{len(graded)}")
    for row in rows:
        if row["group"] in ("short", "boundary") or row["case"] == "prose":
            groups[(row["group"], row["temp"])].append((row["base_tok_s"], row["patch_tok_s"]))
    for (group, temp), rates in groups.items():
        base, patch = (median(values) for values in zip(*rates))
        changes = [100 * (y / x - 1) for x, y in rates]
        delta = median(changes)
        mad = median(abs(value - delta) for value in changes)
        print(
            f"{group} T={temp:g} n={len(rates)}  {base:.2f} -> {patch:.2f} tok/s  "
            f"paired {delta:+.2f}%  MAD {mad:.2f} pp  wins {sum(v > 0 for v in changes)}/{len(rates)}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, nargs="+", required=True)
    parser.add_argument("--patch", type=Path, nargs="+", required=True)
    parser.add_argument("--expect", type=int, help="Expected number of measured pairs")
    parser.add_argument("--csv", type=Path, help="Save matched observations without prompt or response text")
    args = parser.parse_args()
    try:
        rows = list(pairs(load(args.base), load(args.patch)))
        if args.expect is not None and len(rows) != args.expect:
            parser.error(f"Expected {args.expect} pairs and got {len(rows)}")
        describe(rows)
        if args.csv:
            with args.csv.open("x", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    except (ValueError, KeyError, OSError, ZeroDivisionError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
