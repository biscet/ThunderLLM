#!/usr/bin/env python3
"""Recalculate the archived Nano Q3 rates from paired counters and durations."""
import csv
import math
import sys
from pathlib import Path


def rate(rows, side=""):
    intervals = sum(int(row[side + "tokens"]) - 1 for row in rows)
    return 1000 * intervals / sum(float(row[side + "decode_ms"]) for row in rows)


def verify(path):
    sizes = {"launcher": 6, "switches": 24, "fresh": 3, "reuse": 3}
    groups = {name: [] for name in sizes}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["suite"]
            rows = groups[name]
            if int(row["pair"]) != len(rows) + 1:
                raise ValueError(f"{name} pair missing or out of order")
            for side in ("reference_", ""):
                for field in ("prompt_ms", "decode_ms"):
                    value = float(row[side + field])
                    if not math.isfinite(value) or value <= 0:
                        raise ValueError(f"Invalid {side}{field}")
                if not 0 <= int(row[side + "accepted"]) <= int(row[side + "proposed"]):
                    raise ValueError("Invalid MTP counts")
                if not 0 <= int(row["matching_prefix"]) <= int(row[side + "tokens"]):
                    raise ValueError("Invalid matching prefix")
            if name in ("launcher", "switches"):
                expected = (186, 109, 211)[len(rows) % 3], 0, 128, 128, 128
                keys = ("fresh", "cached", "tokens", "reference_tokens", "matching_prefix")
                if tuple(int(row[k]) for k in keys) != expected:
                    raise ValueError("Unexpected short-prompt or token match counts")
                if any(row[k] != row["reference_" + k] for k in ("accepted", "proposed")):
                    raise ValueError("MTP counters differ")
            rows.append(row)

    if {k: len(v) for k, v in groups.items()} != sizes:
        raise ValueError("Incomplete benchmark")
    for name, expected in (("launcher", (102.41, 104.24)), ("switches", (102.66, 104.90)),
                           ("reuse", (97.93, 99.75))):
        rows = groups[name]
        before, after = rate(rows, "reference_"), rate(rows)
        if (round(before, 2), round(after, 2)) != expected:
            raise ValueError(f"Unexpected decode rates for {name}")
        print(f"{name:10} {len(rows):2} pairs   {before:.2f} -> {after:.2f} tokens/s")
    for row in groups["reuse"]:
        if (int(row["fresh"]), int(row["cached"]), int(row["tokens"])) != (4, 261884, 64):
            raise ValueError("Unexpected cached continuation")
    for row, count, pp, tg in zip(groups["fresh"], (8192, 32768, 261888),
                                  (1127.0, 1135.1, 1098.7), (106.8, 110.0, 98.6)):
        if int(row["cached"]) or int(row["fresh"]) != count:
            raise ValueError("Unexpected fresh input length")
        prefill = 1000 * count / float(row["prompt_ms"])
        decode = rate([row])
        if (round(prefill, 1), round(decode, 1)) != (pp, tg):
            raise ValueError(f"Unexpected rates at {count} tokens")
        print(f"{count:6} fresh tokens   prefill {prefill:.1f}   decode {decode:.1f} tokens/s")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("mistral-nano-v3.csv"))
