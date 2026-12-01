# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# The weights the localized GEMM1
# (persistent_pair_src.RoutedExpertGemm1Localized) reads, placed by locality domain.
"""Weights placed by locality domain on GPUs with two (VR200, SM107).

SM ``s`` of a VR200 sits in locality domain ``(s >> 1) & 1``. Streaming reads of its own
domain's memory are faster than of the default (interleaved) memory, and those of the
other domain's slower. ``relocate_by_chunks`` copies a tensor into memory whose
``CHUNK_BYTES`` chunk ``i`` (from the tensor's first byte) lives in domain ``i % 2``.
Its shape, strides, dtype and bytes do not change, only its address: every reader that
takes the address after the copy keeps working, and a kernel that knows a tile's byte
offset can hand it to an SM of the tile's domain (``chunk_domain``).

The copy is mapped with the driver's virtual memory calls, outside PyTorch's caching
allocator, and lives as long as the process: the mapping is never released, so the
DLPack deleter (a ctypes thunk) never runs during interpreter teardown, where it
crashed the process at exit. The driver frees the mapping with the context.
"""

from __future__ import annotations

import ctypes
from functools import cache

import torch

CHUNK_SHIFT = 21
CHUNK_BYTES = 1 << CHUNK_SHIFT  # 2 MB
_KDL_CUDA = 2
_KDL_UINT = 1

# The relocated copies, by address: (bytes, device index). A copy is never freed.
_RELOCATED: dict[int, tuple[int, int]] = {}
_KEPT: list = []


def chunk_domain(offset: int) -> int:
    """The domain of byte ``offset`` of a relocated tensor."""
    return (offset >> CHUNK_SHIFT) & 1


@cache
def domain_count(device_index: int) -> int:
    """The device's locality domains (1 where the driver has no such query)."""
    try:
        from cuda.bindings import driver as cu

        attribute = cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT
        if int(cu.cuInit(0)[0]) != 0:
            return 1
        err, device = cu.cuDeviceGet(device_index)
        if int(err) != 0:
            return 1
        err, count = cu.cuDeviceGetAttribute(attribute, device)
        return int(count) if int(err) == 0 else 1
    except (ImportError, AttributeError):
        return 1


def is_relocated(tensor: torch.Tensor) -> bool:
    """``tensor`` starts at a relocated copy's first byte (so its chunk ``i`` is in
    domain ``i % 2``)."""
    return tensor.is_cuda and tensor.data_ptr() in _RELOCATED


def _check(result):
    err = result[0] if isinstance(result, tuple) else result
    if int(err) != 0:
        raise RuntimeError(f"locality domain allocation failed: {err}")
    rest = result[1:] if isinstance(result, tuple) else ()
    return rest[0] if len(rest) == 1 else rest


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DELETER = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DELETER),
]


@_DELETER
def _never(managed) -> None:
    """The copies are kept for the process (module docstring)."""


_capsule_new = ctypes.pythonapi.PyCapsule_New
_capsule_new.restype = ctypes.py_object
_capsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


def _as_tensor(va: int, nbytes: int, device: torch.device) -> torch.Tensor:
    """A uint8 tensor over ``nbytes`` at ``va``, kept for the process."""
    shape = (ctypes.c_int64 * 1)(nbytes)
    managed = _DLManagedTensor()
    managed.dl_tensor = _DLTensor(
        data=va,
        device=_DLDevice(_KDL_CUDA, device.index),
        ndim=1,
        dtype=_DLDataType(_KDL_UINT, 8, 1),
        shape=shape,
        strides=None,
        byte_offset=0,
    )
    managed.deleter = _never
    raw = torch.utils.dlpack.from_dlpack(
        _capsule_new(ctypes.addressof(managed), b"dltensor", None)
    )
    _KEPT.append((managed, shape, raw))
    return raw


def relocate_by_chunks(tensor: torch.Tensor) -> torch.Tensor:
    """A copy of contiguous ``tensor`` in memory whose ``CHUNK_BYTES`` chunk ``i`` lives
    in locality domain ``i % 2``: same shape, strides, dtype and bytes, a new address.
    The tensor itself on a device without two domains."""
    device = tensor.device
    if domain_count(device.index) != 2:
        return tensor
    if not tensor.is_contiguous():
        raise ValueError("relocate_by_chunks takes a contiguous tensor")
    from cuda.bindings import driver as cu

    nbytes = tensor.numel() * tensor.element_size()
    chunks = -(-nbytes // CHUNK_BYTES)
    size = chunks * CHUNK_BYTES
    va = int(_check(cu.cuMemAddressReserve(size, CHUNK_BYTES, 0, 0)))
    props = []
    for domain in range(2):
        prop = cu.CUmemAllocationProp()
        prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = (
            cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
        )
        prop.location.id = device.index
        prop.location.localized.localityDomainId = domain
        props.append(prop)
    # localized memory maps whole: one allocation per chunk, which the mapping keeps
    for chunk in range(chunks):
        handle = _check(cu.cuMemCreate(CHUNK_BYTES, props[chunk % 2], 0))
        _check(cu.cuMemMap(va + chunk * CHUNK_BYTES, CHUNK_BYTES, 0, handle, 0))
        _check(cu.cuMemRelease(handle))
    access = cu.CUmemAccessDesc()
    access.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    access.location.id = device.index
    access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    _check(cu.cuMemSetAccess(va, size, [access], 1))
    raw = _as_tensor(va, nbytes, device)
    relocated = raw.view(tensor.dtype).view(tensor.shape)
    relocated.copy_(tensor)
    _RELOCATED[va] = (nbytes, device.index)
    return relocated
