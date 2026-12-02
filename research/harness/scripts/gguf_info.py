#!/usr/bin/env python3
"""Read GGUF metadata/tensor descriptors without loading weights or using CUDA."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shlex
import struct
import subprocess


def inspect(path, full_hash=False):
    p = Path(path)
    with p.open('rb') as f:
        def take(n):
            b = f.read(n)
            if len(b) != n:
                raise ValueError('truncated GGUF')
            return b
        def unpack(fmt):
            return struct.unpack('<' + fmt, take(struct.calcsize('<' + fmt)))[0]
        def string(keep=True):
            n = unpack('Q')
            if n > p.stat().st_size:
                raise ValueError('invalid string length')
            if keep:
                return take(n).decode('utf-8', errors='replace')
            f.seek(n, 1)
        formats = {0:'B', 1:'b', 2:'H', 3:'h', 4:'I', 5:'i', 6:'f', 7:'?', 10:'Q', 11:'q', 12:'d'}
        def value(t, keep=True):
            if t in formats:
                return unpack(formats[t])
            if t == 8:
                return string(keep)
            if t == 9:
                kind, n = unpack('I'), unpack('Q')
                if kind in formats:
                    f.seek(struct.calcsize('<' + formats[kind]) * n, 1)
                else:
                    for _ in range(n):
                        value(kind, False)
                return {'array_type': kind, 'array_length': n}
            raise ValueError(f'unsupported metadata type {t}')
        if take(4) != b'GGUF':
            raise ValueError('not GGUF')
        version = unpack('I')
        if version not in [2, 3]:
            raise ValueError(f'unsupported GGUF version {version}')
        n_tensors, n_kv = unpack('Q'), unpack('Q')
        metadata = {}
        for _ in range(n_kv):
            key, kind = string(), unpack('I')
            keep = not key.startswith('tokenizer.')
            val = value(kind, keep)
            if keep:
                metadata[key] = val
        types = Counter()
        for _ in range(n_tensors):
            string(False)
            dims = unpack('I')
            take(8 * dims)
            types[unpack('I')] += 1
            unpack('Q')
        header_end = f.tell()
        f.seek(0)
        header_sha = hashlib.sha256(take(header_end)).hexdigest()
    full_sha = None
    if full_hash:
        h = hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
                h.update(b)
        full_sha = h.hexdigest()
    return dict(path=str(p), size_bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns,
                gguf_version=version, tensor_count=n_tensors, tensor_type_counts=dict(types),
                metadata=metadata, header_bytes=header_end, header_sha256=header_sha,
                full_file_sha256=full_sha, full_file_hash_status='measured' if full_hash else 'not_computed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', nargs='+')
    parser.add_argument('--full-hash', action='store_true')
    parser.add_argument('--ssh')
    args = parser.parse_args()
    if args.ssh:
        command = 'python3 -c ' + shlex.quote(Path(__file__).read_text())
        command += ' ' + ' '.join(shlex.quote(p) for p in args.models)
        if args.full_hash:
            command += ' --full-hash'
        subprocess.run(['ssh', '-o', 'BatchMode=yes', args.ssh, command], check=True)
    else:
        rows = []
        for p in args.models:
            try:
                rows.append(dict(status='verified_metadata', **inspect(p, args.full_hash)))
            except (OSError, ValueError) as e:
                rows.append(dict(path=p, status='unavailable', error=str(e)))
        print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
