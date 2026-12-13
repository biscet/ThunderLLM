"""Independent numerical reference and checker for pv.cu (Python 3 + NumPy)."""
import argparse
import csv
from pathlib import Path

import numpy as np


def check_expansion():
    """Compare the packed half reinterpretation with the E4M3FN definition."""
    raw = np.arange(256, dtype=np.uint16)
    raw = raw[(raw & 127) != 127]
    e, m = ((raw >> 3) & 15).astype(np.int32), raw & 7
    expected = np.ldexp(np.where(e, 8 + m, m).astype(np.float32), np.maximum(1, e) - 10)
    expected[raw >= 128] *= -1
    bits = ((raw & 128) << 8) | ((raw & 127) << 7)
    np.testing.assert_array_equal(bits.view(np.float16).astype(np.float32) * 256, expected)


def batch(first, n):
    """Regenerate the original values and simulate each cache before reduction."""
    index = np.arange(first, first + n, dtype=np.uint32)[:, None]
    x = index * 256 + np.arange(256, dtype=np.uint32)
    x = (x ^ (x >> 16)) * 0x7feb352d
    x = (x ^ (x >> 15)) * 0x846ca68b
    x ^= x >> 16
    v = ((x & 2047).astype(np.float32) - 1024) * np.where(x >> 24 == 0, 1/128, 1/1024).astype(np.float32)
    if first == 0:
        v[0] = 0

    # Q8_0 rounds ties away from zero and stores a binary16 scale.
    q = v.reshape(-1, 32)
    d = np.max(np.abs(q), axis=1, keepdims=True) / 127
    scaled = q * (1 / np.where(d == 0, 1, d))
    q8 = np.copysign(np.floor(np.abs(scaled).astype(np.float64) + 0.5), q) * d.astype(np.float16)

    # E4M3FN rounds to nearest even. Each 128-element group has a power-of-two scale.
    g = v.reshape(-1, 128).astype(np.float64)
    peak = np.max(np.abs(g), axis=1, keepdims=True)
    scale = np.exp2(np.ceil(np.log2(np.where(peak == 0, 1, peak / 448))))
    y = g / scale
    step = np.exp2(np.maximum(-9, np.frexp(y)[1] - 4))
    fp8 = np.rint(y / step) * step * scale

    w = 1 + index % 16
    return np.stack([(w * a.reshape(n, 256)).sum(axis=0, dtype=np.float64) for a in (v, q8, fp8)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', type=Path, help='optional CSV from pv.cu')
    args = parser.parse_args()
    check_expansion()
    measurements = []
    if args.csv:
        with args.csv.open(newline='') as f:
            measurements = list(csv.DictReader(f))
        if len(measurements) != 48:
            raise ValueError('expected 48 paired measurements')

    sums = np.zeros((3, 256))
    start = 0
    for rows in (4096, 32768, 131072, 262144):
        for first in range(start, rows, 1024):
            sums += batch(first, 1024)
        start = rows
        errors = np.linalg.norm(sums[1:] - sums[0], axis=1) / np.linalg.norm(sums[0])
        print(f'{rows} rows, expected relative L2  Q8_0 {errors[0]:.8f}  FP8 {errors[1]:.8f}')
        if measurements:
            samples = [r for r in measurements if int(r['rows']) == rows]
            if sorted(int(r['pair']) for r in samples) != list(range(12)):
                raise ValueError('missing or duplicate measurement pair')
            for r in samples:
                # The device reduces in FP32, whereas the reference uses FP64 sums.
                np.testing.assert_allclose([float(r['q8_rel_l2']), float(r['fp8_rel_l2'])],
                                           errors, rtol=0, atol=2e-6)
            us = np.array([[float(r['q8_us']), float(r['fp8_us'])] for r in samples])
            if not (np.isfinite(us) & (us > 0)).all():
                raise ValueError('invalid event interval')
            q8, fp8 = np.median(us, axis=0)
            ratio = np.median(us[:, 0] / us[:, 1])
            print(f'  median Q8_0 {q8:.3f} us  FP8 {fp8:.3f} us  paired speedup {ratio:.4f}x')


if __name__ == '__main__':
    main()
