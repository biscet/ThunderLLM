#!/usr/bin/env python3
"""Exact dot-product search on two GPUs with resident row shards and compact top-k replies."""
import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from oboro_vram import Bridge


ROWS = 1 << 20
WIDTH, BATCH, K = 512, 8, 10


def top_buffers(device):
    return (torch.empty((BATCH, K), device=device, dtype=torch.int32),
            torch.empty((BATCH, K), device=device, dtype=torch.long))


class Search:
    """Keep the database and all search scratch space on the same GPU."""

    def __init__(self, database, start):
        dev = database.device
        n = database.size(0)
        self.matrix = database.t()
        self.ids = torch.arange(start, start + n, device=dev, dtype=torch.int32)
        self.tie = ROWS - 1 - self.ids
        self.dots = database.new_empty((BATCH, n))
        self.keys = torch.empty_like(self.dots, dtype=torch.int32)
        self.best = top_buffers(dev)

    def run(self, queries):
        torch.mm(queries, self.matrix, out=self.dots)
        # |dot| <= 512 * 1 * 2 = 1024. Every partial sum is exact in FP32.
        # Pack in signed int32 *after* conversion. The lower 20 bits give
        # priority to smaller global IDs, so even equal scores have unique keys.
        self.keys.copy_(self.dots)
        self.keys.mul_(ROWS).add_(self.tie)
        torch.topk(self.keys, K, dim=1, sorted=True, out=self.best)
        return self.best[0]


def decode(keys, scores, ids):
    # Floor division also recovers negative dot products.
    torch.div(keys, ROWS, rounding_mode="floor", out=scores)
    torch.bitwise_not(keys, out=ids)
    ids.bitwise_and_(ROWS - 1)


def verify(full, reference, result, split):
    scores, ids = result
    if not all(torch.equal(x, y) for x, y in zip(reference, result)):
        raise RuntimeError("Single and split top-k results differ")

    # Independently check the packed ranking against the original FP32 dots.
    # Every selected ID must provide its reported value, in strict rank order.
    if not torch.equal(full.dots.gather(1, ids.long()), scores.float()):
        raise RuntimeError("An index does not match its dot product")
    better = (scores[:, :-1] > scores[:, 1:]) | (
        (scores[:, :-1] == scores[:, 1:]) & (ids[:, :-1] < ids[:, 1:]))
    if not better.all().item():
        raise RuntimeError("Duplicate or unordered results")
    # Exactly K rows must outrank or equal the last selected (score, ID).
    cutoff = scores[:, -1:].float()
    winners = (full.dots > cutoff) | ((full.dots == cutoff) & (full.ids <= ids[:, -1:]))
    if not (winners.sum(dim=1) == K).all().item():
        raise RuntimeError("A better candidate was omitted")
    expected = torch.arange(split - 3, split - 3 + K, device=ids.device, dtype=ids.dtype)
    if not torch.equal(ids[0], expected):
        raise RuntimeError("Cross-shard tie resolution failed")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev_a", type=int, help="CUDA ordinal for queries, merge and single-GPU baseline")
    parser.add_argument("dev_b", type=int, help="CUDA ordinal for the second shard")
    parser.add_argument("--first-rows", type=int, default=ROWS // 2)
    parser.add_argument("--route", choices=("auto", "pipeline", "runtime"), default="auto")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--run", action="store_true", required=True,
                        help="benchmark a 2 GiB FP32 database plus a second shard on two GPUs")
    args = parser.parse_args()
    a, b, split = args.dev_a, args.dev_b, args.first_rows
    if a == b or min(a, b) < 0 or max(a, b) >= torch.cuda.device_count():
        parser.error("Pass two distinct visible CUDA device indices")
    if not K <= split <= ROWS - K:
        parser.error(f"--first-rows must be in [{K}, {ROWS - K}]")
    if args.warmup < 1 or args.repeats < 1:
        parser.error("Warmup and repeat counts must be positive")
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    else:
        torch.backends.cuda.matmul.allow_tf32 = False

    sa, sb = torch.cuda.Stream(device=a), torch.cuda.Stream(device=b)
    receive = torch.cuda.Stream(device=a)
    with Bridge(a, b, route=args.route) as bridge, torch.cuda.stream(sa):
        rng = torch.Generator(device=f"cuda:{a}").manual_seed(7)
        opts = dict(device=f"cuda:{a}", dtype=torch.float32, generator=rng)
        database = torch.randint(-2, 3, (ROWS, WIDTH), **opts)
        queries = torch.randint(-1, 2, (BATCH, WIDTH), **opts)
        # Deliberately tie 13 maxima across the split for the first query.
        queries[0].fill_(1)
        database[:, 0].zero_()
        database[split - 3:split + K].fill_(2)

        # A retains the entire 2 GiB database for comparison. The distributed
        # path reads only its prefix and B's independently resident suffix.
        full = Search(database, 0)
        local = Search(database[:split], 0)
        with torch.cuda.stream(sb):
            db_b = torch.empty((ROWS - split, WIDTH), dtype=torch.float32, device=f"cuda:{b}")
            queries_b = db_b.new_empty(queries.shape)
            remote = Search(db_b, split)

        incoming = torch.empty_like(local.best[0])
        candidates = incoming.new_empty((BATCH, 2 * K))
        merged = top_buffers(database.device)
        reference = (torch.empty_like(incoming), torch.empty_like(incoming))
        result = (torch.empty_like(incoming), torch.empty_like(incoming))
        # The only database transfer is outside the warmup and timed calls.
        bridge.copy(db_b, database[split:], producer=sa, consumer=sb)

        def single():
            decode(full.run(queries), *reference)

        def sharded():
            bridge.submit(queries_b, queries, producer=sa, consumer=sb)
            local_best = local.run(queries)
            with torch.cuda.stream(sb):
                remote_best = remote.run(queries_b)
            ready = bridge.submit(incoming, remote_best, producer=sb, consumer=receive)
            sa.wait_event(ready)
            torch.cat((local_best, incoming), dim=1, out=candidates)
            torch.topk(candidates, K, dim=1, sorted=True, out=merged)
            decode(merged[0], *result)

        # A's final synchronization covers B and the return copy via ready.
        # It also retires the merge's read of incoming before the next overwrite.
        for _ in range(args.warmup):
            single()
            sa.synchronize()
            sharded()
            sa.synchronize()
        verify(full, reference, result, split)
        sa.synchronize()

        runs = (single, sharded)
        samples = [[], []]
        for i in range(args.repeats):
            for index in (i % 2, 1 - i % 2):
                start = time.perf_counter_ns()
                runs[index]()
                sa.synchronize()
                samples[index].append((time.perf_counter_ns() - start) / 1e6)
        verify(full, reference, result, split)

    print(f"PASS exact top-{K} for {BATCH} queries on {ROWS:,} x {WIDTH} FP32 vectors, TF32 off")
    print(f"CUDA {a} + {b}, rows {split:,} + {ROWS - split:,}, route={args.route}")
    print(f"Per batch: {queries.numel() * queries.element_size():,} query bytes out, "
          f"{incoming.numel() * incoming.element_size():,} candidate bytes back")
    print(f"Median latency over {args.repeats} calls after {args.warmup} warmups per path")
    print(f"Single GPU {a}       {statistics.median(samples[0]):.3f} ms")
    print(f"Two GPUs           {statistics.median(samples[1]):.3f} ms including transfers and merge")


if __name__ == "__main__":
    main()
