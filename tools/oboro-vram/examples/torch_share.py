#!/usr/bin/env python3
"""Exercise tensor transfers and a split allocation on two CUDA devices."""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from oboro_vram import Bridge, version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev_a", type=int)
    parser.add_argument("dev_b", type=int)
    parser.add_argument("--route", choices=("auto", "pipeline", "runtime"), default="auto")
    args = parser.parse_args()
    a, b = args.dev_a, args.dev_b
    if a == b or min(a, b) < 0 or max(a, b) >= torch.cuda.device_count():
        parser.error("Pass two distinct visible CUDA device indices")

    # 4 MiB plus a short tail to exercise the final partial transfer.
    count = (1 << 20) + 37
    producer = torch.cuda.Stream(device=a)
    consumer = torch.cuda.Stream(device=b)
    with Bridge(a, b, route=args.route) as bridge:
        print(f"Oboro VRAM {version()}, route={args.route}, pinned={bridge.pinned_bytes} bytes")
        with torch.cuda.stream(producer):
            src = torch.arange(count, device=f"cuda:{a}", dtype=torch.int32)
            src.mul_(3).add_(7)
            back = torch.empty_like(src)
        with torch.cuda.stream(consumer):
            dst = torch.full((count,), -1, device=f"cuda:{b}", dtype=torch.int32)
        nbytes = src.numel() * src.element_size()
        done = bridge.submit(dst, src, producer=producer, consumer=consumer)
        del src  # The bridge keeps its storage live while the copy runs.
        with torch.cuda.stream(consumer):
            dst.add_(11)  # Ordered after the copy without a host-side wait.
        bridge.copy(back, dst, producer=consumer, consumer=producer)
        expected = torch.arange(count, dtype=torch.int32).mul_(3).add_(18)
        if not done.query() or not torch.equal(back.cpu(), expected):
            raise AssertionError("Stream-ordered round trip failed")
        bridge.sync()

        # A nonzero offset and an uneven split exercise both device segments.
        pad = 32
        with bridge.alloc(nbytes + 2 * pad, a_bytes=pad + nbytes // 2) as buf:
            print("Shard sizes in bytes", [shard.nbytes for shard in buf.shards])
            buf.scatter(dst, offset=pad, stream=consumer)
            with torch.cuda.stream(producer):
                back.zero_()
            buf.gather(back, offset=pad, stream=producer)
            if not torch.equal(back.cpu(), expected):
                raise AssertionError("Split-buffer round trip failed")

        # Fail before touching CUDA memory on malformed requests.
        for invalid in (
            lambda: bridge.copy(back, dst[::2]),
            lambda: bridge.copy(back, dst[:-1]),
            lambda: bridge.copy(back, dst, nbytes=nbytes + 1),
            lambda: bridge.copy(back, expected),
            lambda: bridge.submit(back, dst, producer=producer),
        ):
            try:
                invalid()
            except ValueError:
                continue
            raise AssertionError("Invalid tensor transfer was accepted")
    print(f"PASS PyTorch CUDA {a} -> {b} -> {a}, {nbytes} bytes, split gather/scatter")


if __name__ == "__main__":
    main()
