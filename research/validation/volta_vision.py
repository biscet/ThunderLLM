"""Replay the Qwen4 vision checks against an already running local llama-server."""

import argparse
import base64
import csv
import hashlib
import json
import struct
import sys
import time
import urllib.request
import zlib


def image(size, color):
    def chunk(kind, data):
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    background = bytes([246, 246, 246])
    paint = bytes([[224, 42, 30], [23, 53, 224], [22, 173, 53]][color])
    blank = b"\0" + background * size
    if color == 1:
        width = size // 3
        middle = b"\0" + paint * width + background * (size - 2 * width) + paint * width
    else:
        margin = background * (size // 4)
        middle = b"\0" + margin + paint * (size // 2) + margin
    border = blank * (size // 4)
    header = struct.pack(">2I5B", size, size, 8, 2, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(border + middle * (size // 2) + border))
           + chunk(b"IEND", b""))
    url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def cases():
    yield "text", [], "List the even numbers between one and ten."
    yield "small", [image(256, 0)], "Какая фигура в центре и какого она цвета? Кратко."
    yield "medium", [image(512, 1)], "How many blue rectangles are visible? Where are they?"
    yield "large", [image(1024, 2)], "Describe the image in two sentences."
    yield "multi", [image(256, k) for k in (1, 0, 2, 0)], "List each picture in order, naming its color and shapes."
    yield "unequal", [image(256, 1), image(512, 2)], "Назови цвета на первом и втором изображении по порядку."


def payload(media, question, temp):
    return {
        "messages": [{"role": "user", "content": media + [{"type": "text", "text": question}]}],
        "max_tokens": 56, "temperature": temp, "seed": 424242,
        "return_tokens": True, "verbose": True, "stream": False,
        "cache_prompt": False, "id_slot": 0,
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
    }


def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def reference(path, label):
    expected = {}
    with open(path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["run"] != label:
                continue
            key = row["case"], int(row["repeat"]), float(row["temperature"])
            if key in expected:
                raise ValueError(f"duplicate reference row {key}")
            expected[key] = (int(row["prompt_tokens"]), row["finish"], row["token_sha256"], row["text_sha256"])
    if len(expected) != 24:
        raise ValueError(f"expected 24 rows for {label} in {path}")
    return expected


def measure(url, run, writer, expected=None):
    mismatches = 0
    inputs = list(cases())
    for repeat in range(3):
        for name, media, question in inputs:
            if repeat == 0 and name not in ("small", "multi"):
                continue
            for temp in ([0] if repeat == 0 else [0, 0.65]):
                data = json.dumps(payload(media, question, temp), ensure_ascii=False).encode()
                req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
                start = time.monotonic()
                with urllib.request.urlopen(req, timeout=60) as response:
                    result = json.load(response)
                wall = (time.monotonic() - start) * 1000
                verbose, t, choice = result["__verbose"], result["timings"], result["choices"][0]
                ids = verbose["tokens"]
                if not ids or len(ids) != t["predicted_n"] or verbose["truncated"] or t["cache_n"]:
                    raise ValueError(f"{name} requires all token IDs and an uncached, untruncated prompt")
                if repeat:
                    output = (choice["finish_reason"], digest(ids), digest(choice["message"].get("content")))
                    writer.writerow([run, name, repeat, temp, t["prompt_n"], t["cache_n"], t["prompt_ms"],
                                     round(wall, 3), len(ids), *output])
                    key = name, repeat, temp
                    if expected is not None and (t["prompt_n"], *output) != expected[key]:
                        mismatches += 1
                        print(f"output mismatch {key}", file=sys.stderr)
    return mismatches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--run", required=True, help="Short label for the build and projector configuration")
    parser.add_argument("--compare", nargs=2, metavar=("CSV", "LABEL"), help="Fail on a different output")
    args = parser.parse_args()
    baseline = reference(*args.compare) if args.compare else None
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["run", "case", "repeat", "temperature", "prompt_tokens", "cached", "prompt_ms",
                     "wall_ms", "generated", "finish", "token_sha256", "text_sha256"])
    changes = measure(f"http://127.0.0.1:{args.port}/v1/chat/completions", args.run, output, baseline)
    if changes:
        sys.exit(f"{changes} of 24 outputs differed")
