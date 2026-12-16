#!/usr/bin/env python3
"""Opt-in large allocation on two idle GPUs, with a bounded host probe."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from oboro_vram import Bridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev_a", type=int)
    parser.add_argument("dev_b", type=int)
    parser.add_argument("total_gib", type=int)
    parser.add_argument("--run", action="store_true", required=True,
                        help="allocate the requested GiB across two idle GPUs")
    args = parser.parse_args()
    if args.total_gib < 1:
        parser.error("total_gib must be positive")
    size = args.total_gib << 30
    with Bridge(args.dev_a, args.dev_b) as bridge, bridge.alloc(size, reserve=1 << 30) as data:
        a, b = data.shards
        print("Automatic split in MiB", a.nbytes >> 20, b.nbytes >> 20)
        payload = bytes(range(251)) * 50000
        start = a.nbytes - 5 * (1 << 20) - 7
        if start < 0 or start + len(payload) > size:
            raise RuntimeError("Choose a size that spills at least 8 MiB beyond the first GPU")
        data.write(payload, offset=start)
        if b"".join(data.iter_read(len(payload), start, chunk=1 << 20)) != payload:
            raise AssertionError("Boundary mismatch")
        if size > 128 << 20:
            try:
                data.read()
            except ValueError:
                pass
            else:
                raise AssertionError("Unbounded read should be rejected")
        print("PASS automatic split, streamed", len(payload), "bytes across boundary")


if __name__ == "__main__":
    main()
