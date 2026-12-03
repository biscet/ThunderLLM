#!/usr/bin/env python3
"""CPU-only numerical gate for full teacher-forced logits."""

import argparse, array, json, math, struct, sys
from contextlib import closing
from pathlib import Path

HEADER = struct.Struct("<8s5I")
RECORD = struct.Struct("<3I")


class Dump:
    def __init__(self, path):
        self.path = Path(path)
        self.f = self.path.open("rb")
        raw = self.f.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise ValueError("truncated header: " + str(path))
        magic, self.passes, self.rows, self.vocab, self.prefix, self.context = (
            HEADER.unpack(raw)
        )
        if (
            magic != b"TLMCOR1\0"
            or self.passes != 2
            or not (0 < self.rows <= 1024 and 0 < self.vocab <= 2_000_000)
        ):
            raise ValueError("invalid dump header")
        self.record_bytes = RECORD.size + 4 * self.vocab
        if (
            self.path.stat().st_size
            != HEADER.size + self.passes * self.rows * self.record_bytes
        ):
            raise ValueError("truncated/extra dump bytes: " + str(path))

    def close(self):
        if hasattr(self, "f"):
            self.f.close()

    def __del__(self):
        self.close()

    def row(self, p, r):
        self.f.seek(HEADER.size + (p * self.rows + r) * self.record_bytes)
        ident = RECORD.unpack(self.f.read(RECORD.size))
        v = array.array("f")
        v.frombytes(self.f.read(4 * self.vocab))
        if sys.byteorder != "little":
            v.byteswap()
        if ident[0] != p or ident[1] != self.prefix - 1 + r or ident[2] >= self.vocab:
            raise ValueError("unexpected pass/position/target")
        if not all(map(math.isfinite, v)):
            raise ValueError("NaN/Inf full logits: " + str(self.path))
        return ident, v

    def header(self):
        return dict(
            passes=self.passes,
            rows=self.rows,
            vocab=self.vocab,
            prefix=self.prefix,
            context=self.context,
        )


def summary(v, target):
    top = max(range(len(v)), key=v.__getitem__)
    mx = float(v[top])
    z = mx + math.log(math.fsum(math.exp(float(x) - mx) for x in v))
    return top, z, float(v[target]) - z


class Metric:
    def __init__(self):
        self.count = 0
        self.sq = 0.0
        self.refsq = 0.0
        self.maxabs = 0.0
        self.lp = []
        self.anll = []
        self.bnll = []
        self.kl = []
        self.mismatches = []

    def row(self, a, b, position, target):
        at, az, alp = summary(a, target)
        bt, bz, blp = summary(b, target)
        ss = rr = kk = 0.0
        ma = 0.0
        for x, y in zip(a, b):
            d = float(y) - x
            ss += d * d
            rr += float(x) * x
            ma = max(ma, abs(d))
            kk += math.exp(float(x) - az) * ((float(x) - az) - (float(y) - bz))
        self.count += len(a)
        self.sq += ss
        self.refsq += rr
        self.maxabs = max(self.maxabs, ma)
        self.lp.append(blp - alp)
        self.anll.append(-alp)
        self.bnll.append(-blp)
        self.kl.append(kk)
        if at != bt:
            self.mismatches.append(position)

    def result(self, threshold):
        a = math.fsum(self.anll) / len(self.anll)
        b = math.fsum(self.bnll) / len(self.bnll)
        r = dict(
            finite=True,
            logit_count=self.count,
            max_abs_logit=self.maxabs,
            rmse_logit=math.sqrt(self.sq / self.count),
            normalized_rmse_logit=math.sqrt(self.sq / max(self.refsq, 1e-300)),
            max_abs_target_logprob_delta=max(map(abs, self.lp)),
            baseline_mean_nll=a,
            candidate_mean_nll=b,
            mean_nll_delta=b - a,
            max_abs_mean_nll_delta=abs(b - a),
            baseline_perplexity=math.exp(a),
            candidate_perplexity=math.exp(b),
            mean_kl_baseline_to_candidate=math.fsum(self.kl) / len(self.kl),
            max_kl_baseline_to_candidate=max(self.kl),
            top1_mismatches=len(self.mismatches),
            mismatches=self.mismatches,
        )
        r["failed_checks"] = [
            k for k, v in threshold.items() if (not r[k] if k == "finite" else r[k] > v)
        ]
        r["passed"] = not r["failed_checks"]
        return r


def compare(baseline, candidate):
    thresholds = json.loads(Path(__file__).with_name("thresholds.json").read_text())
    with closing(Dump(baseline)) as x, closing(Dump(candidate)) as y:
        if x.header() != y.header() or (x.prefix, x.rows, x.context) != (128, 32, 2048):
            raise ValueError("Incorrect input dimensions")
        metrics = {
            name: Metric()
            for name in (
                "cross_pass_0",
                "cross_pass_1",
                "baseline_reset",
                "candidate_reset",
            )
        }
        for r in range(x.rows):
            xi, x0 = x.row(0, r)
            xj, x1 = x.row(1, r)
            yi, y0 = y.row(0, r)
            yj, y1 = y.row(1, r)
            if not xi[1:] == xj[1:] == yi[1:] == yj[1:]:
                raise ValueError("Fixed token IDs or positions differ")
            metrics["cross_pass_0"].row(x0, y0, *xi[1:])
            metrics["cross_pass_1"].row(x1, y1, *xi[1:])
            metrics["baseline_reset"].row(x0, x1, *xi[1:])
            metrics["candidate_reset"].row(y0, y1, *xi[1:])
        results = {
            name: metric.result(
                thresholds[
                    "reset_repeat" if name.endswith("_reset") else "cross_runtime"
                ]
            )
            for name, metric in metrics.items()
        }
        return dict(
            passed=all(r["passed"] for r in results.values()),
            header=x.header(),
            comparisons=results,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    try:
        result = compare(args.baseline, args.candidate)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError, struct.error):
        parser.exit(1, "Invalid or unreadable logits or thresholds\n")
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
