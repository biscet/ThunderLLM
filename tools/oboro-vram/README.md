# Oboro VRAM developer tools

Build and exercise the [CUDA bridge](../../ggml/src/ggml-cuda/oboro/ovr.h) independently of ThunderLLM. A logical buffer spans two device allocations. Host reads and writes can cross the split. Each GPU kernel uses its own shard's pointer and length.

## Build and test

Use Linux, CMake 3.22 or later, a C++17 compiler and CUDA Toolkit 12 or later with support for your GPUs. Run these commands from the repository root.

```sh
cd tools/oboro-vram
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Set `CMAKE_CUDA_ARCHITECTURES` at configure time when targeting specific GPU architectures. Tests use CUDA ordinals 0 and 1 in the current process. Set `CUDA_VISIBLE_DEVICES` before running them to select a pair. The build itself runs no benchmarks.

- `transport` checks transfer routes, stream dependencies, bounds and cleanup.
- `shards` fills and verifies 128 MiB with kernels on both GPUs, including a write across the split. It requires another 1 GiB free on each GPU.
- `python-api` checks the ctypes bindings when CMake finds Python 3.8 or later.

## Python

From `tools/oboro-vram`, the bindings find `build/liboboro_vram.so` automatically. Set `OVR_LIBRARY` to an absolute path for another build directory.

```sh
PYTHONPATH=python python3 - <<'PY'
from oboro_vram import Bridge

with Bridge(0, 1) as bridge:
    with bridge.alloc(8 << 20, a_bytes=5 << 20) as buf:
        offset = buf.shards[1].offset - 4
        buf.write(b"abcdefgh", offset)
        assert buf.read(8, offset) == b"abcdefgh"
PY
```

Omit `a_bytes` to fill the first device before using the second. The Python allocator reserves 256 MiB of free space per used device by default. Use `iter_read()` for ranges over 128 MiB.

## Examples and benchmarks

```sh
build/sharded 0 1
build/ovr-bench 0 1 quick
```

The [CUDA example](examples/sharded.cu) accepts optional total and first-shard sizes in MiB. The [C++ benchmark](tools/bench.cpp) verifies the bytes before reporting transfer times. Its `full` and `sweep` modes run larger transfers or compare pipeline configurations.

The following commands require CUDA-enabled PyTorch. Run them on idle GPUs. The search example keeps a 2 GiB database on GPU A for its baseline, plus a copy of the second shard on GPU B. Both paths need additional workspace.

```sh
python3 examples/torch_share.py 0 1
python3 tools/torch_bench.py 0 1 --run
python3 examples/split_linear.py 0 1 --run
python3 examples/split_search.py 0 1 --run
```

Use `--first-rows` on either split example to change the partition. Timings include per-call transfers and exclude initial weight or database placement. Performance depends on the interconnect and workload.

For an optional allocation test, run `python3 tests/large_pool.py 0 1 TOTAL_GIB --run`. Choose a size that spills onto GPU B and leaves 1 GiB free on each device. This test checks a bounded region across the split.

## Ownership and ordering

The default route uses the CUDA runtime when peer access is supported and a pinned host pipeline otherwise. For asynchronous copies, pass streams covering all prior source writes and destination accesses. Wait for the returned event or `bridge.sync()` before modifying the source. Keep both allocations live until the transfer completes.

In C or C++, serialize calls on each bridge and its buffers. Finish kernels before freeing their shards, then release the bridge. Read `ovr_error()` on the calling thread after a nonzero status.
