#!/usr/bin/env python3
"""Native CUDA integration test using ctypes and the Python standard library."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from oboro_vram import Bridge, OVRError, version


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def rejects(error, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"Expected {error.__name__} from {fn.__name__}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev_a", type=int)
    parser.add_argument("dev_b", type=int)
    args = parser.parse_args()
    a, b = args.dev_a, args.dev_b
    rejects(ValueError, Bridge, a, a)
    rejects(ValueError, Bridge, a, b, slots=1 << 32)
    chunk, slots = 1 << 20, 2
    n = 3 * chunk + 29
    payload = (bytes(range(256)) * (n // 256 + 1))[:n]
    with Bridge(a, b, chunk=chunk, slots=slots, route="pipeline") as bridge:
        print(f"Oboro VRAM {version()}, peer {a}->{b}={bridge.peer(a, b)}, "
              f"{b}->{a}={bridge.peer(b, a)}, pinned={bridge.pinned_bytes} bytes")
        check(bridge.pinned_bytes == 2 * chunk * slots, "Unexpected pipeline staging size")
        rejects(ValueError, bridge.alloc, n, a_bytes=n + 1)
        rejects(OVRError, bridge.alloc, n, reserve=(1 << 64) - 1)
        with bridge.alloc(2 * n, a_bytes=n) as buf:
            left, right = buf.shards
            check(buf.nbytes == 2 * n, "Wrong logical size")
            check((left.device, left.offset, left.nbytes) == (a, 0, n), "Wrong first shard")
            check((right.device, right.offset, right.nbytes) == (b, n, n), "Wrong second shard")
            check(left.ptr and right.ptr, "Missing shard pointer")
            buf.write(payload)
            buf.write(bytearray(n), offset=n)
            bridge.copy_raw(right.ptr, left.ptr, n)
            check(buf.read(n, offset=n) == payload, "Blocking copy failed")
            buf.write(bytearray(n))
            bridge.submit_raw(left.ptr, right.ptr, n, keepalive=(buf,))
            bridge.sync()
            check(buf.read(n) == payload, "Submitted copy failed")
            offset = n - n // 2
            buf.write(memoryview(payload), offset=offset)
            check(buf.read(n, offset=offset) == payload, "Host transfer across split failed")
            dst = bytearray(n)
            check(buf.readinto(dst, offset) == n and dst == payload, "readinto failed")
            rejects(TypeError, buf.readinto, payload, offset)
            check(b"".join(buf.iter_read(n, offset, chunk=512003)) == payload, "Chunked read failed")
            rejects(ValueError, next, buf.iter_read(chunk=0))
            with bridge.alloc(n, a_bytes=n) as scratch:
                check(scratch.shard(1).nbytes == 0, "Expected empty second shard")
                ptr = scratch.shard(0).ptr
                buf.gather_raw(ptr, n, offset=offset)
                check(scratch.read() == payload, "Gather across split failed")
                buf.write(bytearray(n), offset=offset)
                buf.scatter_raw(ptr, n, offset=offset)
                check(buf.read(n, offset=offset) == payload, "Scatter across split failed")
            check(scratch.closed, "Context manager did not release scratch storage")
            rejects(RuntimeError, scratch.read)
            rejects(ValueError, buf.read, 1, offset=buf.nbytes)
            rejects(ValueError, buf.write, b"x", offset=-1)
            rejects(ValueError, buf.shard, 2)
            rejects(ValueError, bridge.copy_raw, left.ptr, left.ptr, n)
            rejects(OVRError, buf.gather_raw, left.ptr, 1)
            check(buf.read(offset=buf.nbytes) == b"", "Bad empty read")
        orphan = bridge.alloc(4096)
        check(sum(part.nbytes for part in orphan.shards) == 4096, "Automatic split failed")
    check(bridge.closed and orphan.closed, "Bridge did not release child buffers")
    bridge.close()
    orphan.close()
    rejects(RuntimeError, bridge.sync)
    check("torch" not in sys.modules, "ctypes path unexpectedly imported PyTorch")
    print(f"PASS ctypes CUDA {a} <-> {b}, {n} bytes per shard")


if __name__ == "__main__":
    main()
