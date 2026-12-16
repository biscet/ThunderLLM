#!/usr/bin/env python3
"""Compare cross-device torch.Tensor.copy_ with Bridge.copy, including completion."""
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
    parser.add_argument("a", type=int)
    parser.add_argument("b", type=int)
    parser.add_argument("--run", action="store_true", required=True,
                        help="benchmark cross-device transfers up to 64 MiB")
    args = parser.parse_args()
    a, b = args.a, args.b
    torch.manual_seed(174)
    print("mode,source,destination,bytes,repetitions,median_us,GB_s,verified")
    with Bridge(a, b) as br:
        for size in (4096, 1 << 20, 8 << 20, 64 << 20):
            for src, dst in ((a, b), (b, a)):
                x = torch.randint(0, 256, (size,), dtype=torch.uint8, device=f"cuda:{src}")
                targets = [torch.empty_like(x, device=f"cuda:{dst}") for _ in range(2)]
                s, d = (torch.cuda.current_stream(dev) for dev in (src, dst))
                s.synchronize()
                d.synchronize()
                times = [[], []]
                repeats = 11 if size >= 8 << 20 else 51
                for i in range(-2, repeats):
                    for mode in (i % 2, 1 - i % 2):
                        if not i:
                            targets[mode].zero_()
                            d.synchronize()
                        start = time.perf_counter_ns()
                        if mode == 0:
                            targets[0].copy_(x, non_blocking=True)
                        else:
                            br.copy(targets[1], x)
                        s.synchronize()
                        d.synchronize()
                        if i >= 0:
                            times[mode].append((time.perf_counter_ns() - start) / 1000)
                expected = x.cpu()
                for j, name in enumerate(("torch.copy_", "bridge.copy")):
                    if not torch.equal(expected, targets[j].cpu()):
                        raise RuntimeError(f"{name} data mismatch")
                    us = statistics.median(times[j])
                    print(f"{name},{src},{dst},{size},{repeats},{us:.3f},{size/(1000*us):.5f},1",
                          flush=True)


if __name__ == "__main__":
    main()
