"""Packed frames for the default CPU stabilizer. Each result owns its pixels."""
import ctypes as C
from ctypes.util import find_library
import os
import sys
from threading import Lock
from typing import NamedTuple
import weakref

GRAY8, BGR24, BGRA32, RGBA32, NV12 = range(5)


class Output(NamedTuple):
    pixels: bytes
    valid: bool
    measurement: tuple
    correction: tuple


class Stream:
    """Use as a context manager. Serializes operations on this stream."""

    def __init__(self, width, height, format=GRAY8, library=None):
        if (any(type(x) is not int for x in (width, height, format))
                or not 66 <= width <= 8192 or not 66 <= height <= 8192
                or format not in range(5) or (format == NV12 and (width | height) & 1)):
            raise ValueError("invalid dimensions or format")
        name = library or os.getenv("VSTAB_LIBRARY") or find_library("vstab")
        if not name:
            name = "vstab.dll" if os.name == "nt" else "libvstab.dylib" if sys.platform == "darwin" else "libvstab.so"
        lib = self._lib = C.CDLL(name)
        lib.vstab_create.argtypes = [C.c_int] * 3
        lib.vstab_create.restype = C.c_void_p
        lib.vstab_destroy.argtypes = [C.c_void_p]
        lib.vstab_destroy.restype = None
        lib.vstab_step.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t,
                                   C.POINTER(C.c_void_p), C.POINTER(C.c_double)]
        lib.vstab_step.restype = C.c_int
        scale = (2, 6, 8, 8, 3)[format]
        self._input = width * height * scale // 2
        self._output = (width - 64) * (height - 64) * scale // 2
        self._lock = Lock()
        self._draining = False
        self._handle = lib.vstab_create(width, height, format)
        if not self._handle:
            raise MemoryError("could not create stream")
        self._release = weakref.finalize(self, lib.vstab_destroy, self._handle)

    def push(self, frame):
        view = memoryview(frame).cast("B")
        if len(view) != self._input:
            raise ValueError("expected one packed frame")
        return self._step(bytes(view))

    def flush(self):
        """Call until None. Subsequent input requires a new stream."""
        return self._step(None)

    def _step(self, data):
        with self._lock:
            if not self._release.alive or (self._draining and data is not None):
                raise RuntimeError("stream is closed or draining")
            self._draining = data is None
            output, motion = C.c_void_p(), (C.c_double * 8)()
            status = self._lib.vstab_step(self._handle, data, len(data) if data else 0,
                                          C.byref(output), motion)
            if status < 0:
                self._release()
                raise RuntimeError("stabilization failed")
            if status:
                return Output(C.string_at(output, self._output), status == 2,
                              tuple(motion[:4]), tuple(motion[4:]))

    def close(self):
        with self._lock:
            self._release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
