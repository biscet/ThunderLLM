#!/usr/bin/env python3
"""Compare one GPU with an output-sharded linear layer on two CUDA devices."""
import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from oboro_vram import Bridge


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev_a", type=int, help="CUDA ordinal for input, output and baseline")
    parser.add_argument("dev_b", type=int, help="CUDA ordinal for the second output shard")
    parser.add_argument("--route", choices=("auto", "pipeline", "runtime"), default="auto")
    parser.add_argument("--first-rows", type=int, default=4096, help="output rows on A (1..8191)")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--run", action="store_true", required=True,
                        help="benchmark an 8192 x 4096 FP32 linear layer on two GPUs")
    args = parser.parse_args()
    a, b = args.dev_a, args.dev_b
    rows, width, batch = 8192, 4096, 128
    split = args.first_rows
    if a == b or min(a, b) < 0 or max(a, b) >= torch.cuda.device_count():
        parser.error("Pass two distinct visible CUDA device indices")
    if not 0 < split < rows or args.warmup < 1 or args.repeats < 1:
        parser.error("Use 1..8191 first rows and positive warmup and repeat counts")

    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    else:
        torch.backends.cuda.matmul.allow_tf32 = False

    sa = torch.cuda.Stream(device=a)
    sb = torch.cuda.Stream(device=b)
    receive = torch.cuda.Stream(device=a)
    with Bridge(a, b, route=args.route) as bridge, torch.cuda.stream(sa):
        # W @ X uses output-major storage. Each output shard is contiguous.
        # All partial sums are exact integers: 4096 * 3 * 3 < 2**24.
        rng = torch.Generator(device=f"cuda:{a}").manual_seed(7)
        opts = dict(device=f"cuda:{a}", dtype=torch.float32, generator=rng)
        weight = torch.randint(-3, 4, (rows, width), **opts)
        x = torch.randint(-3, 4, (width, batch), **opts)
        reference = weight.new_empty((rows, batch))
        result = torch.empty_like(reference)
        local, tail = result[:split], result[split:]
        wa = weight[:split]  # Keep the full weight on A for the baseline.
        with torch.cuda.stream(sb):
            wb = torch.empty((rows - split, width), dtype=torch.float32, device=f"cuda:{b}")
            xb = wb.new_empty(x.shape)
            yb = wb.new_empty(tail.shape)

        # One-time weight placement and allocation are outside both timings.
        bridge.copy(wb, weight[split:], producer=sa, consumer=sb)

        def single():
            torch.mm(weight, x, out=reference)

        def sharded():
            # B waits only for X. A can compute while that copy is in flight.
            bridge.submit(xb, x, producer=sa, consumer=sb)
            torch.mm(wa, x, out=local)
            with torch.cuda.stream(sb):
                torch.mm(wb, xb, out=yb)
            # Only the disjoint tail is written by the return stream.
            ready = bridge.submit(tail, yb, producer=sb, consumer=receive)
            sa.wait_event(ready)

        def verify():
            result.fill_(float("nan"))
            receive.wait_stream(sa)
            single()
            sharded()
            if not torch.equal(reference, result):
                raise RuntimeError("The complete split output differs from the single-GPU result")
            sa.synchronize()

        verify()
        for _ in range(args.warmup):
            single()
            sa.synchronize()
            sharded()
            sa.synchronize()

        # Measure complete calls, alternating order to limit clock drift.
        # In both cases sa is the sole completion point for the host.
        samples = [[], []]
        runs = (single, sharded)
        for i in range(args.repeats):
            for index in (i % 2, 1 - i % 2):
                start = time.perf_counter_ns()
                runs[index]()
                sa.synchronize()
                samples[index].append((time.perf_counter_ns() - start) / 1e6)
        verify()

    print(f"PASS {rows * batch:,} FP32 values match exactly, TF32 off")
    print(f"CUDA {a} + {b}, output rows {split} + {rows - split}, route={args.route}")
    print(f"Median latency over {args.repeats} calls after {args.warmup} warmups per path")
    print(f"Single GPU {a}       {statistics.median(samples[0]):.3f} ms")
    print(f"Two GPUs           {statistics.median(samples[1]):.3f} ms including input and output copies")


if __name__ == "__main__":
    main()
