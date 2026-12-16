"""ctypes bindings for Oboro VRAM. All lengths, offsets and reserves are bytes.

Set OVR_LIBRARY to the shared object before first use. PyTorch is imported
only by tensor methods. Transfers are bytewise and do not build autograd
graphs. Stream arguments must cover all prior accesses to the corresponding
range. Use the context managers to complete outstanding work before release.
"""
import ctypes as C
import operator
import os
import threading
import weakref
from collections import deque
from enum import IntEnum
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

__all__ = ["Bridge", "Buffer", "Shard", "Route", "OVRError", "version"]


class OVRError(RuntimeError):
    """Error returned by the native bridge."""


class Route(IntEnum):
    AUTO = 0
    PIPELINE = 1
    RUNTIME = 2


class Shard(NamedTuple):
    """A borrowed device pointer. Valid only while its Buffer is open."""
    device: int
    ptr: int
    offset: int
    nbytes: int


_P, _I, _U, _Z = C.c_void_p, C.c_int, C.c_uint, C.c_size_t
_MAX = _Z(-1).value
_INT_MAX = _U(-1).value >> 1


@lru_cache(maxsize=1)
def _library():
    root = Path(__file__).resolve().parents[1]
    paths = ([Path(os.environ["OVR_LIBRARY"]).expanduser().resolve()]
             if os.environ.get("OVR_LIBRARY") else
             [root / d / "liboboro_vram.so" for d in ("lib", "build")])
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        raise FileNotFoundError("Set OVR_LIBRARY. Checked " + ", ".join(map(str, paths)))
    lib = C.CDLL(str(path))
    signatures = {
        "error": (C.c_char_p,), "version": (C.c_char_p,),
        "create": (_I, C.POINTER(_P), _I, _I, _Z, _U, _I),
        "destroy": (_I, _P), "sync": (_I, _P),
        "peer": (_I, _P, _I, _I, C.POINTER(_I)), "pinned_bytes": (_Z, _P),
        "copy": (_I, _P, _P, _P, _Z), "submit": (_I, _P, _P, _P, _Z, _P, _P),
        "alloc": (_I, _P, C.POINTER(_P), _Z, _Z, _Z),
        "free": (_I, _P), "size": (_Z, _P),
        "shard": (_I, _P, _U, C.POINTER(_I), C.POINTER(_P), C.POINTER(_Z), C.POINTER(_Z)),
        **{name: (_I, _P, _Z, _P, _Z) for name in ("read", "write", "scatter", "gather")},
    }

    def check(code, fn, args):
        if code:
            msg = (lib.ovr_error() or b"unknown error").decode("utf-8", "replace")
            raise OVRError(f"{fn.__name__} ({code}): {msg}")
        return code

    for name, (result, *args) in signatures.items():
        fn = getattr(lib, "ovr_" + name)
        fn.restype, fn.argtypes = result, args
        if result is _I:
            fn.errcheck = check
    return lib


def version():
    """Return the version reported by the loaded native library."""
    return _library().ovr_version().decode("utf-8", "replace")


def _uint(name, value, limit=_MAX, minimum=0):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    value = operator.index(value)
    if not minimum <= value <= limit:
        raise ValueError(f"{name} must be in [{minimum}, {limit}]")
    return value


def _ptr(value, nbytes=0):
    if isinstance(value, _P):
        value = value.value
    if value is None:
        value = 0
    return _uint("pointer", value, _MAX - max(0, nbytes - 1), int(bool(nbytes)))


def _disjoint(dst, src, nbytes):
    dst, src = _ptr(dst, nbytes), _ptr(src, nbytes)
    if abs(dst - src) < nbytes:
        raise ValueError("Source and destination ranges overlap")
    return dst, src


def _tensor(t, devices, stream):
    import torch
    if not isinstance(t, torch.Tensor):
        raise TypeError("Expected a PyTorch tensor")
    if not t.is_cuda or t.device.index not in devices:
        raise ValueError(f"Tensor must be on one of CUDA devices {devices}")
    if t.layout != torch.strided or not t.is_contiguous():
        raise ValueError("Tensor must have contiguous strided storage")
    if t.is_conj() or t.is_neg():
        raise ValueError("Resolve conjugate and negative views before transferring")
    if stream is None:
        stream = torch.cuda.current_stream(t.device)
    if not isinstance(stream, torch.cuda.Stream) or stream.device != t.device:
        raise ValueError(f"Expected a CUDA stream on {t.device}")
    return t.numel() * t.element_size(), stream


def _mark_written(t):
    import torch
    increment = getattr(torch.autograd.graph, "increment_version", None)
    if increment is not None:
        increment(t)


class _Resource:
    _handle = None

    @property
    def closed(self):
        return self._handle is None

    def _open(self):
        if self.closed:
            raise RuntimeError(f"{type(self).__name__} is closed")
        return self._handle

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        if not self.closed:
            try:
                self.close()
            except Exception:
                pass


class Bridge(_Resource):
    """Connect two process-local CUDA ordinals. chunk and slots of 0 use native defaults."""

    def __init__(self, dev_a, dev_b, *, chunk=0, slots=0, route="auto"):
        a = _uint("dev_a", dev_a, _INT_MAX)
        b = _uint("dev_b", dev_b, _INT_MAX)
        if a == b:
            raise ValueError("Two distinct CUDA devices are required")
        if isinstance(route, str):
            try:
                route = Route[route.upper()]
            except KeyError:
                raise ValueError("route must be auto, pipeline or runtime") from None
        self.devices = (a, b)
        self.route = Route(_uint("route", route, 2))
        chunk, slots = _uint("chunk", chunk), _uint("slots", slots, _U(-1).value)
        self._lock = threading.RLock()
        self._buffers = weakref.WeakSet()
        self._pending = deque()
        self._lib = _library()
        handle = _P()
        self._lib.ovr_create(C.byref(handle), a, b, chunk, slots, self.route)
        self._handle = handle

    @property
    def pinned_bytes(self):
        with self._lock:
            return self._lib.ovr_pinned_bytes(self._open())

    def peer(self, src, dst):
        """Return whether CUDA supports direct peer access in this direction."""
        src, dst = _uint("src", src, _INT_MAX), _uint("dst", dst, _INT_MAX)
        if {src, dst} != set(self.devices):
            raise ValueError("Expected the two different bridge devices")
        flag = _I()
        with self._lock:
            self._lib.ovr_peer(self._open(), src, dst, C.byref(flag))
        return bool(flag.value)

    def alloc(self, nbytes, *, a_bytes=None, reserve=256 << 20):
        """Allocate nbytes with a 256 MiB reserve per used device by default.

        a_bytes=None lets the native allocator choose the first shard size.
        Set a_bytes explicitly to force the split, including 0 or nbytes.
        """
        nbytes = _uint("nbytes", nbytes, minimum=1)
        split = _MAX if a_bytes is None else _uint("a_bytes", a_bytes, nbytes)
        reserve = _uint("reserve", reserve)
        with self._lock:
            handle = _P()
            self._lib.ovr_alloc(self._open(), C.byref(handle), nbytes, split, reserve)
            buf = Buffer(self, handle)
            self._buffers.add(buf)
            return buf

    def copy_raw(self, dst, src, nbytes):
        """Blocking device-pointer copy. Caller guarantees readiness and capacity."""
        n = _uint("nbytes", nbytes, minimum=1)
        dst, src = _disjoint(dst, src, n)
        with self._lock:
            self._lib.ovr_copy(self._open(), dst, src, n)

    def submit_raw(self, dst, src, nbytes, *, producer=0, consumer=0, keepalive=()):
        """Submit device pointers and stream handles. Keep ranges live until sync().

        keepalive can hold allocation owners. Caller guarantees capacity, device
        and stream ownership, and must prevent writes to src until completion.
        """
        n = _uint("nbytes", nbytes, minimum=1)
        dst, src = _disjoint(dst, src, n)
        producer, consumer = _ptr(producer), _ptr(consumer)
        with self._lock:
            handle = self._open()
            self._pending.append([None, keepalive])
            self._lib.ovr_submit(handle, dst, src, n, producer, consumer)

    def _transfer(self, dst, src, nbytes, producer, consumer, asynchronous):
        with self._lock:
            handle = self._open()
            ns, producer = _tensor(src, self.devices, producer)
            nd, consumer = _tensor(dst, self.devices, consumer)
            if dst.device == src.device:
                raise ValueError("Source and destination must be on different GPUs")
            if nbytes is None and ns != nd:
                raise ValueError("Tensor byte lengths differ. Specify nbytes for a prefix copy")
            n = _uint("nbytes", ns if nbytes is None else nbytes, min(ns, nd), 1)
            d, s = _disjoint(dst.data_ptr(), src.data_ptr(), n)
            if not asynchronous:
                producer.synchronize()
                consumer.synchronize()
                self._lib.ovr_copy(handle, d, s, n)
                _mark_written(dst)
                return dst
            while self._pending and self._pending[0][0] is not None and self._pending[0][0].query():
                self._pending.popleft()
            # Retain owners before enqueue, even if a native call or event record fails.
            entry = [None, dst, src, producer, consumer]
            self._pending.append(entry)
            self._lib.ovr_submit(handle, d, s, n, producer.cuda_stream, consumer.cuda_stream)
            _mark_written(dst)
            entry[0] = consumer.record_event()
            return entry[0]

    def copy(self, dst, src, nbytes=None, *, producer=None, consumer=None):
        """Copy between contiguous CUDA tensors, waiting for both streams first.

        Returns dst. Streams default to the current stream on each device.
        Omit nbytes for equal-sized buffers or specify a byte prefix.
        """
        return self._transfer(dst, src, nbytes, producer, consumer, False)

    def submit(self, dst, src, nbytes=None, *, producer=None, consumer=None):
        """Enqueue a byte copy between contiguous CUDA tensors and return a CUDA event.

        Streams default to each device's current stream. The producer must cover
        src writes and the consumer all prior dst accesses. Subsequent consumer
        work can use dst. Before overwriting src, wait for the returned event
        or call sync(). Do not resize or rebind either storage while in flight.
        """
        return self._transfer(dst, src, nbytes, producer, consumer, True)

    def sync(self):
        """Wait for submitted copies, then release retained allocation owners."""
        with self._lock:
            self._lib.ovr_sync(self._open())
            self._pending.clear()

    def close(self):
        """Drain outstanding work and release all child buffers before the bridge."""
        with self._lock:
            if self.closed:
                return
            error = None
            try:
                self.sync()
            except Exception as exc:
                error = exc
            for buf in list(self._buffers):
                try:
                    buf._free()
                except Exception as exc:
                    error = error or exc
            handle, self._handle = self._handle, None
            try:
                self._lib.ovr_destroy(handle)
            finally:
                self._pending.clear()
            if error is not None:
                raise error


class Buffer(_Resource):
    """A logical byte buffer returned by Bridge.alloc(). All range methods block."""

    def __init__(self, bridge, handle):
        self._bridge = bridge
        self._lib = bridge._lib
        self._lock = bridge._lock
        self._handle = handle

    @property
    def nbytes(self):
        with self._lock:
            return self._lib.ovr_size(self._open())

    def shard(self, index):
        index = _uint("index", index, 1)
        dev, ptr, off, size = _I(), _P(), _Z(), _Z()
        with self._lock:
            self._lib.ovr_shard(self._open(), index, C.byref(dev), C.byref(ptr),
                                C.byref(off), C.byref(size))
        return Shard(dev.value, ptr.value or 0, off.value, size.value)

    @property
    def shards(self):
        with self._lock:
            return self.shard(0), self.shard(1)

    def _range(self, offset, nbytes):
        size = self.nbytes
        offset = _uint("offset", offset, size)
        n = size - offset if nbytes is None else _uint("nbytes", nbytes, size - offset)
        return offset, n

    def write(self, data, offset=0):
        """Write a contiguous Python buffer, including any embedded NUL bytes."""
        view = memoryview(data).cast("B")
        with self._lock:
            off, n = self._range(offset, view.nbytes)
            for start in range(0, n, 8 << 20):
                part = view[start:start + (8 << 20)]
                array = C.c_ubyte * len(part)
                host = array.from_buffer_copy(part) if part.readonly else array.from_buffer(part)
                self._lib.ovr_write(self._open(), off + start, host, len(part))

    def readinto(self, target, offset=0):
        """Fill a caller-owned writable contiguous host buffer without extra copies."""
        view = memoryview(target).cast("B")
        if view.readonly:
            raise TypeError("Expected a writable host buffer")
        with self._lock:
            off, n = self._range(offset, view.nbytes)
            if n:
                host = (C.c_ubyte * n).from_buffer(view)
                self._lib.ovr_read(self._open(), off, host, n)
            return n

    def iter_read(self, nbytes=None, offset=0, chunk=8 << 20):
        """Stream a large range in bounded chunks. Keep the buffer live during iteration."""
        step = _uint("chunk", chunk, 128 << 20, minimum=1)
        off, n = self._range(offset, nbytes)
        for start in range(0, n, step):
            yield self.read(min(step, n - start), off + start)

    def read(self, nbytes=None, offset=0):
        """Return up to 128 MiB of bytes. For larger ranges use iter_read or readinto."""
        with self._lock:
            off, n = self._range(offset, nbytes)
            if n > 128 << 20:
                raise ValueError("read() exceeds 128 MiB. Use iter_read() or readinto()")
            host = C.create_string_buffer(n)
            if n:
                self._lib.ovr_read(self._open(), off, host, n)
            return host.raw

    def _gpu(self, gather, ptr, offset, nbytes):
        off, n = self._range(offset, nbytes)
        if n:
            fn = self._lib.ovr_gather if gather else self._lib.ovr_scatter
            fn(self._open(), off, _ptr(ptr, n), n)

    def gather_raw(self, dst, nbytes, offset=0):
        """Copy to a ready, disjoint device allocation of at least nbytes."""
        with self._lock:
            self._gpu(True, dst, offset, _uint("nbytes", nbytes))

    def scatter_raw(self, src, nbytes, offset=0):
        """Copy from a ready, disjoint device allocation of at least nbytes."""
        with self._lock:
            self._gpu(False, src, offset, _uint("nbytes", nbytes))

    def _tensor_range(self, gather, tensor, offset, nbytes, stream):
        with self._lock:
            size, stream = _tensor(tensor, self._bridge.devices, stream)
            n = size if nbytes is None else _uint("nbytes", nbytes, size)
            off, n = self._range(offset, n)
            if n:
                stream.synchronize()
                self._gpu(gather, tensor.data_ptr(), off, n)
                if gather:
                    _mark_written(tensor)

    def gather(self, dst, offset=0, nbytes=None, *, stream=None):
        """Gather a range into dst after waiting on its CUDA stream. Return dst."""
        self._tensor_range(True, dst, offset, nbytes, stream)
        return dst

    def scatter(self, src, offset=0, nbytes=None, *, stream=None):
        """Scatter a contiguous CUDA tensor into the buffer after its stream completes."""
        self._tensor_range(False, src, offset, nbytes, stream)

    def _free(self):
        if not self.closed:
            handle, self._handle = self._handle, None
            self._bridge._buffers.discard(self)
            self._lib.ovr_free(handle)

    def close(self):
        with self._lock:
            if not self.closed and self._bridge._pending:
                self._bridge.sync()
            self._free()
