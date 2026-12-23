#!/usr/bin/env python3
"""
Offline packer: GGUF -> .q4arc (v1, 64-byte aligned binary format for Intel Arc SYCL).

Supports:
  - Fast vectorized conversion with NumPy (recommended for multi-GB models via `uv run --with numpy`)
  - Zero-dependency pure-Python fallback for small models and CTest synthetic fixtures
  - Q4_ARC_G32 (4.50 bpw), Q4_ARC_G128 (4.125 bpw), and FP16 numerical verification mode
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore
    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False

MAGIC = b"Q4ARC\x00\x00\x00"
VERSION = 1
ALIGNMENT = 64
PAGE_ALIGN = 4096

FLAG_NONE = 0
FLAG_HAS_TOKENIZER = 1 << 0
FLAG_FP16_VERIFY = 1 << 1

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_BF16 = 2
DTYPE_Q4_ARC_G32 = 3
DTYPE_Q4_ARC_G128 = 4
DTYPE_I32 = 5
DTYPE_U8 = 6
DTYPE_Q8_ARC_G32 = 7

# GGUF constants
GGUF_VALUE_TYPES = {
    0: ("B", 1),
    1: ("b", 1),
    2: ("H", 2),
    3: ("h", 2),
    4: ("I", 4),
    5: ("i", 4),
    6: ("f", 4),
    7: ("?", 1),
    8: ("str", 0),
    9: ("arr", 0),
    10: ("Q", 8),
    11: ("q", 8),
    12: ("d", 8),
}

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_BF16 = 30
GGML_TYPE_MXFP4 = 39

IQ4_NL_LUT = [
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
]

MXFP4_LUT = [
    0,  1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
]


def align_up(val: int, align: int = ALIGNMENT) -> int:
    return (val + align - 1) & ~(align - 1)


def f32_to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def f16_bits_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def quantize_q4_arc_f32_list(values: list[float], group_size: int) -> tuple[bytes, list[float]]:
    """Pure-Python reference Q4_ARC packer (exact match with core/tensor.hpp)."""
    n = len(values)
    assert n % group_size == 0 and group_size in (32, 128)
    n_groups = n // group_size
    n_sub32 = n // 32

    scales_bits: list[int] = []
    scales_f32: list[float] = []
    for g in range(n_groups):
        grp = values[g * group_size : (g + 1) * group_size]
        amax = max(abs(x) for x in grp)
        raw_scale = amax / 7.0 if amax > 0.0 else 0.0
        bits = f32_to_f16_bits(raw_scale)
        scales_bits.append(bits)
        scales_f32.append(f16_bits_to_f32(bits))

    qs = bytearray(n // 2)
    deq = [0.0] * n

    for sb in range(n_sub32):
        g = (sb * 32) // group_size
        sc = scales_f32[g]
        inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
        base = sb * 32
        out_base = sb * 16
        for j in range(16):
            q_lo = max(-8, min(7, int(round(values[base + j] * inv_sc)))) if sc > 0.0 else 0
            q_hi = max(-8, min(7, int(round(values[base + j + 16] * inv_sc)))) if sc > 0.0 else 0
            u_lo = q_lo + 8
            u_hi = q_hi + 8
            qs[out_base + j] = (u_lo & 0x0F) | ((u_hi & 0x0F) << 4)
            deq[base + j] = float(q_lo) * sc
            deq[base + j + 16] = float(q_hi) * sc

    qs_padded = bytes(qs) + b"\x00" * (align_up(len(qs), ALIGNMENT) - len(qs))
    scales_bytes = struct.pack(f"<{len(scales_bits)}H", *scales_bits)
    total = qs_padded + scales_bytes
    total += b"\x00" * (align_up(len(total), ALIGNMENT) - len(total))
    return total, deq


def quantize_q4_arc_numpy(arr: Any, group_size: int) -> bytes:
    """Fast vectorized NumPy Q4_ARC packer (bit-identical to pure-Python reference)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    n = flat.size
    assert n % group_size == 0 and group_size in (32, 128)

    grouped = flat.reshape(-1, group_size)
    amax = np.max(np.abs(grouped), axis=1)
    scales_f16 = (amax / 7.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)

    # Avoid divide-by-zero RuntimeWarning when an entire group is all zeros
    inv_scales = np.zeros_like(scales_f32)
    nz = scales_f32 > 0.0
    inv_scales[nz] = 1.0 / scales_f32[nz]
    inv_scales = inv_scales.reshape(-1, 1)
    q = np.clip(np.rint(grouped * inv_scales), -8, 7).astype(np.int32)
    u = (q + 8).astype(np.uint8).reshape(-1, 32)
    packed = (u[:, :16] & 0x0F) | ((u[:, 16:] & 0x0F) << 4)
    qs_bytes = packed.tobytes()

    qs_pad = align_up(len(qs_bytes), ALIGNMENT) - len(qs_bytes)
    scales_bytes = scales_f16.tobytes()
    total_len = len(qs_bytes) + qs_pad + len(scales_bytes)
    end_pad = align_up(total_len, ALIGNMENT) - total_len
    return qs_bytes + (b"\x00" * qs_pad) + scales_bytes + (b"\x00" * end_pad)


def quantize_q8_arc_numpy(arr_f32: Any, group_size: int = 32) -> bytes:
    """Lossless symmetric 8-bit group-32 quantization (1:1 precision with GGUF Q8_0)."""
    flat = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1)
    n = flat.size
    assert n % group_size == 0 and group_size == 32

    grouped = flat.reshape(-1, 32)
    amax = np.max(np.abs(grouped), axis=1)
    scales_f16 = (amax / 127.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)

    inv_scales = np.zeros_like(scales_f32)
    nz = scales_f32 > 0.0
    inv_scales[nz] = 1.0 / scales_f32[nz]
    q = np.clip(np.rint(grouped * inv_scales.reshape(-1, 1)), -127, 127).astype(np.int8)
    qs_bytes = q.tobytes()

    qs_pad = align_up(len(qs_bytes), ALIGNMENT) - len(qs_bytes)
    scales_bytes = scales_f16.tobytes()
    total_len = len(qs_bytes) + qs_pad + len(scales_bytes)
    end_pad = align_up(total_len, ALIGNMENT) - total_len
    return qs_bytes + (b"\x00" * qs_pad) + scales_bytes + (b"\x00" * end_pad)


@dataclass
class PendingTensor:
    name: str
    dtype: int
    shape: list[int]  # row-major [d0, ..., K]
    payload: bytes


def write_q4arc_file(
    out_path: Path,
    metadata: dict[str, Any],
    tensors: list[PendingTensor],
    flags: int = FLAG_NONE,
) -> None:
    meta_bytes = json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    header_size = 128
    metadata_offset = align_up(header_size, ALIGNMENT)
    tensor_table_offset = align_up(metadata_offset + len(meta_bytes), ALIGNMENT)
    tensor_table_size = len(tensors) * 128
    data_offset = align_up(tensor_table_offset + tensor_table_size, PAGE_ALIGN)

    entries_blob = bytearray()
    rel_off = 0
    for t in tensors:
        name_b = t.name.encode("utf-8")
        if len(name_b) >= 64:
            raise ValueError(f"Tensor name exceeds 63 bytes: {t.name}")
        name_padded = name_b + b"\x00" * (64 - len(name_b))
        ndim = len(t.shape)
        if not (1 <= ndim <= 4):
            raise ValueError(f"Invalid ndim={ndim} for tensor {t.name}")
        shape4 = list(t.shape) + [1] * (4 - ndim)
        entry = struct.pack(
            "<64sII4QQQQ",
            name_padded,
            t.dtype,
            ndim,
            shape4[0],
            shape4[1],
            shape4[2],
            shape4[3],
            rel_off,
            len(t.payload),
            0,
        )
        assert len(entry) == 128
        entries_blob.extend(entry)
        rel_off = align_up(rel_off + len(t.payload), ALIGNMENT)

    data_size = rel_off
    file_size = data_offset + data_size

    header = struct.pack(
        "<8sIIIIQQQQQQQ6Q",
        MAGIC,
        VERSION,
        flags,
        ALIGNMENT,
        len(tensors),
        metadata_offset,
        len(meta_bytes),
        tensor_table_offset,
        tensor_table_size,
        data_offset,
        data_size,
        file_size,
        0, 0, 0, 0, 0, 0,
    )
    assert len(header) == 128

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(b"\x00" * (metadata_offset - f.tell()))
        f.write(meta_bytes)
        f.write(b"\x00" * (tensor_table_offset - f.tell()))
        f.write(entries_blob)
        f.write(b"\x00" * (data_offset - f.tell()))
        for t in tensors:
            pos = f.tell()
            assert (pos - data_offset) % ALIGNMENT == 0
            f.write(t.payload)
            pad = align_up(len(t.payload), ALIGNMENT) - len(t.payload)
            if pad:
                f.write(b"\x00" * pad)
        assert f.tell() == file_size


def generate_test_fixture(out_path: Path) -> None:
    """Generates a deterministic synthetic .q4arc file for CTest round-trip verification."""
    # 1) 1D F32 norm tensor [64]
    norm_vals = [1.0 + 0.01 * i for i in range(64)]
    norm_bytes = struct.pack(f"<{len(norm_vals)}f", *norm_vals)

    # 2) 2D F16 tensor [32, 64]
    fp16_vals = [math.sin(i * 0.13) * 0.5 for i in range(32 * 64)]
    fp16_bytes = struct.pack(f"<{len(fp16_vals)}e", *fp16_vals)

    # 3) 2D Q4_ARC_G32 tensor [32, 128] + exact expected dequantized FP32 reference
    w32_vals = [math.sin(i * 0.07) * 1.75 + math.cos(i * 0.03) * 0.5 for i in range(32 * 128)]
    q4_g32_bytes, q4_g32_deq = quantize_q4_arc_f32_list(w32_vals, 32)
    q4_g32_ref_bytes = struct.pack(f"<{len(q4_g32_deq)}f", *q4_g32_deq)

    # 4) 2D Q4_ARC_G128 tensor [16, 256] + exact expected dequantized FP32 reference
    w128_vals = [math.cos(i * 0.05) * 2.0 - math.sin(i * 0.02) * 0.3 for i in range(16 * 256)]
    q4_g128_bytes, q4_g128_deq = quantize_q4_arc_f32_list(w128_vals, 128)
    q4_g128_ref_bytes = struct.pack(f"<{len(q4_g128_deq)}f", *q4_g128_deq)

    metadata = {
        "format": "q4arc",
        "format_version": VERSION,
        "architecture": "qwen35_fixture",
        "block_count": 1,
        "embedding_length": 128,
        "quant_mode": "q4_g32",
    }

    tensors = [
        PendingTensor("test.norm.weight", DTYPE_F32, [64], norm_bytes),
        PendingTensor("test.fp16.weight", DTYPE_F16, [32, 64], fp16_bytes),
        PendingTensor("test.q4_g32.weight", DTYPE_Q4_ARC_G32, [32, 128], q4_g32_bytes),
        PendingTensor("test.q4_g32.ref_f32", DTYPE_F32, [32, 128], q4_g32_ref_bytes),
        PendingTensor("test.q4_g128.weight", DTYPE_Q4_ARC_G128, [16, 256], q4_g128_bytes),
        PendingTensor("test.q4_g128.ref_f32", DTYPE_F32, [16, 256], q4_g128_ref_bytes),
    ]
    write_q4arc_file(out_path, metadata, tensors, flags=FLAG_NONE)
    print(f"[packer] Wrote test fixture '{out_path}' ({out_path.stat().st_size} bytes, {len(tensors)} tensors)")


# ---------------------------------------------------------------------------
# GGUF Reader & Converter (uses NumPy for fast multi-GB conversion)
# ---------------------------------------------------------------------------

def _read_gguf_str(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", errors="replace")


def _read_gguf_val(f, vtype: int, keep_large_arrays: bool = False) -> Any:
    if vtype == 8:
        return _read_gguf_str(f)
    if vtype == 9:
        etype, count = struct.unpack("<IQ", f.read(12))
        if not keep_large_arrays and count > 256:
            if etype == 8:
                for _ in range(count):
                    (n,) = struct.unpack("<Q", f.read(8))
                    f.seek(n, 1)
            else:
                _, sz = GGUF_VALUE_TYPES[etype]
                f.seek(sz * count, 1)
            return None
        return [_read_gguf_val(f, etype, keep_large_arrays) for _ in range(count)]
    fmt, sz = GGUF_VALUE_TYPES[vtype]
    return struct.unpack("<" + fmt, f.read(sz))[0]


def _ggml_tensor_nbytes(ggml_type: int, numel: int) -> int:
    if ggml_type == GGML_TYPE_F32:
        return numel * 4
    if ggml_type in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return numel * 2
    if ggml_type == GGML_TYPE_Q8_0:
        assert numel % 32 == 0
        return (numel // 32) * 34  # 2B fp16 scale + 32B int8
    if ggml_type in (GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL):
        assert numel % 32 == 0
        return (numel // 32) * 18  # 2B fp16 scale + 16B nibbles
    if ggml_type == GGML_TYPE_Q5_0:
        assert numel % 32 == 0
        return (numel // 32) * 22  # 2B fp16 scale + 4B qh + 16B nibbles
    if ggml_type == GGML_TYPE_Q5_1:
        assert numel % 32 == 0
        return (numel // 32) * 24  # 2B fp16 scale + 2B fp16 min + 4B qh + 16B nibbles
    if ggml_type == GGML_TYPE_MXFP4:
        assert numel % 32 == 0
        return (numel // 32) * 17  # 1B E8M0 scale + 16B nibbles
    if ggml_type == GGML_TYPE_Q4_K:
        assert numel % 256 == 0
        return (numel // 256) * 144
    if ggml_type == GGML_TYPE_Q5_K:
        assert numel % 256 == 0
        return (numel // 256) * 176
    if ggml_type == GGML_TYPE_Q6_K:
        assert numel % 256 == 0
        return (numel // 256) * 210
    if ggml_type == GGML_TYPE_IQ2_S:
        assert numel % 256 == 0
        return (numel // 256) * 82
    if ggml_type == GGML_TYPE_IQ3_XXS:
        assert numel % 256 == 0
        return (numel // 256) * 98
    if ggml_type == GGML_TYPE_IQ3_S:
        assert numel % 256 == 0
        return (numel // 256) * 110
    raise NotImplementedError(f"Unsupported GGML tensor type id={ggml_type}")


def _unpack_kquant_scales_mins(scales_u8: Any) -> tuple[Any, Any]:
    """Unpacks 8 6-bit (scale, min) pairs from [nb, 12] uint8 array (exact ggml get_scale_min_k4)."""
    sc0_3 = scales_u8[:, 0:4] & 63
    m0_3 = scales_u8[:, 4:8] & 63
    sc4_7 = (scales_u8[:, 8:12] & 0x0F) | ((scales_u8[:, 0:4] >> 6) << 4)
    m4_7 = (scales_u8[:, 8:12] >> 4) | ((scales_u8[:, 4:8] >> 6) << 4)
    sc = np.concatenate([sc0_3, sc4_7], axis=1).astype(np.float32)  # [nb, 8]
    mn = np.concatenate([m0_3, m4_7], axis=1).astype(np.float32)    # [nb, 8]
    return sc, mn


def _decode_ggml_to_f32_numpy(raw: bytes, ggml_type: int, numel: int) -> Any:
    if ggml_type == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype=np.float32, count=numel)
    if ggml_type == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype=np.float16, count=numel).astype(np.float32)
    if ggml_type == GGML_TYPE_BF16:
        u16 = np.frombuffer(raw, dtype=np.uint16, count=numel)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)
    if ggml_type == GGML_TYPE_Q8_0:
        nb = numel // 32
        blk_dt = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
        blocks = np.frombuffer(raw, dtype=blk_dt, count=nb)
        return (blocks["qs"].astype(np.float32) * blocks["d"].astype(np.float32)[:, None]).reshape(-1)
    if ggml_type == GGML_TYPE_Q4_0:
        nb = numel // 32
        blk_dt = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
        blocks = np.frombuffer(raw, dtype=blk_dt, count=nb)
        qs = blocks["qs"]
        lo = (qs & 0x0F).astype(np.int32) - 8
        hi = ((qs >> 4) & 0x0F).astype(np.int32) - 8
        vals = np.concatenate([lo, hi], axis=1).astype(np.float32)
        return (vals * blocks["d"].astype(np.float32)[:, None]).reshape(-1)
    if ggml_type == GGML_TYPE_Q5_0:
        nb = numel // 32
        blk_dt = np.dtype([("d", "<f2"), ("qh", "<u4"), ("qs", "u1", (16,))])
        blocks = np.frombuffer(raw, dtype=blk_dt, count=nb)
        d = blocks["d"].astype(np.float32)[:, None]
        qh = blocks["qh"][:, None]  # [nb, 1] uint32
        qs = blocks["qs"]           # [nb, 16] uint8
        j_lo = np.arange(16, dtype=np.uint32)[None, :]
        j_hi = np.arange(16, 32, dtype=np.uint32)[None, :]
        xh_0 = (((qh >> j_lo) & 1) << 4).astype(np.int32)
        xh_1 = (((qh >> j_hi) & 1) << 4).astype(np.int32)
        lo = ((qs & 0x0F).astype(np.int32) | xh_0) - 16
        hi = (((qs >> 4) & 0x0F).astype(np.int32) | xh_1) - 16
        vals = np.concatenate([lo, hi], axis=1).astype(np.float32)
        return (vals * d).reshape(-1)
    if ggml_type == GGML_TYPE_Q5_1:
        nb = numel // 32
        blk_dt = np.dtype([("d", "<f2"), ("m", "<f2"), ("qh", "<u4"), ("qs", "u1", (16,))])
        blocks = np.frombuffer(raw, dtype=blk_dt, count=nb)
        d = blocks["d"].astype(np.float32)[:, None]
        m = blocks["m"].astype(np.float32)[:, None]
        qh = blocks["qh"][:, None]  # [nb, 1] uint32
        qs = blocks["qs"]           # [nb, 16] uint8
        j_lo = np.arange(16, dtype=np.uint32)[None, :]
        j_hi = np.arange(16, 32, dtype=np.uint32)[None, :]
        xh_0 = (((qh >> j_lo) & 1) << 4).astype(np.int32)
        xh_1 = (((qh >> j_hi) & 1) << 4).astype(np.int32)
        lo = (qs & 0x0F).astype(np.int32) | xh_0
        hi = ((qs >> 4) & 0x0F).astype(np.int32) | xh_1
        vals = np.concatenate([lo, hi], axis=1).astype(np.float32)
        return (vals * d + m).reshape(-1)
    if ggml_type == GGML_TYPE_MXFP4:
        nb = numel // 32
        blk_dt = np.dtype([("e", "u1"), ("qs", "u1", (16,))])
        blocks = np.frombuffer(raw, dtype=blk_dt, count=nb)
        e = blocks["e"].astype(np.uint32)
        # Exact ggml_e8m0_to_fp32_half: e < 2 -> 0x00200000 << e, else (e - 1) << 23
        bits = np.where(e < 2, np.uint32(0x00200000) << e, (e - np.uint32(1)) << np.uint32(23)).astype(np.uint32)
        d = bits.view(np.float32)[:, None]
        lut = np.asarray(MXFP4_LUT, dtype=np.float32)
        qs = blocks["qs"]
        lo = lut[qs & 0x0F]
        hi = lut[(qs >> 4) & 0x0F]
        vals = np.concatenate([lo, hi], axis=1)
        return (vals * d).reshape(-1)
    if ggml_type == GGML_TYPE_IQ4_NL:
        nb = numel // 32
        blk_dt = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
        blocks = np.frombuffer(raw, dtype=blk_dt, count=nb)
        lut = np.asarray(IQ4_NL_LUT, dtype=np.float32)
        qs = blocks["qs"]
        lo = lut[qs & 0x0F]
        hi = lut[(qs >> 4) & 0x0F]
        vals = np.concatenate([lo, hi], axis=1)
        return (vals * blocks["d"].astype(np.float32)[:, None]).reshape(-1)
    if ggml_type == GGML_TYPE_Q4_K:
        nb = numel // 256
        blk_dt = np.dtype([("d", "<f2"), ("dmin", "<f2"), ("scales", "u1", (12,)), ("qs", "u1", (128,))])
        blocks = np.frombuffer(raw, dtype=blk_dt, count=nb)
        d = blocks["d"].astype(np.float32)[:, None]        # [nb, 1]
        dmin = blocks["dmin"].astype(np.float32)[:, None]  # [nb, 1]
        sc, mn = _unpack_kquant_scales_mins(blocks["scales"])  # [nb, 8]
        d_sc = (d * sc)[:, :, None]     # [nb, 8, 1]
        dm_mn = (dmin * mn)[:, :, None] # [nb, 8, 1]
        qs = blocks["qs"].reshape(nb, 4, 32)
        lo = (qs & 0x0F).astype(np.float32)
        hi = ((qs >> 4) & 0x0F).astype(np.float32)
        # Interleave into 8 sub-blocks of 32: [lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3]
        q_8x32 = np.stack([lo, hi], axis=2).reshape(nb, 8, 32)
        return (q_8x32 * d_sc - dm_mn).reshape(-1)
    if ggml_type == GGML_TYPE_Q5_K:
        nb = numel // 256
        blk_dt = np.dtype([
            ("d", "<f2"), ("dmin", "<f2"),
            ("scales", "u1", (12,)), ("qh", "u1", (32,)), ("qs", "u1", (128,)),
        ])
        blocks = np.frombuffer(raw, dtype=blk_dt, count=nb)
        d = blocks["d"].astype(np.float32)[:, None]
        dmin = blocks["dmin"].astype(np.float32)[:, None]
        sc, mn = _unpack_kquant_scales_mins(blocks["scales"])
        d_sc = (d * sc)[:, :, None]
        dm_mn = (dmin * mn)[:, :, None]
        qs = blocks["qs"].reshape(nb, 4, 32)
        qh = blocks["qh"]  # [nb, 32]
        out = np.empty((nb, 8, 32), dtype=np.float32)
        for k in range(4):
            h1 = (((qh >> (2 * k)) & 1) << 4).astype(np.float32)
            h2 = (((qh >> (2 * k + 1)) & 1) << 4).astype(np.float32)
            out[:, 2 * k, :] = (qs[:, k, :] & 0x0F).astype(np.float32) + h1
            out[:, 2 * k + 1, :] = ((qs[:, k, :] >> 4) & 0x0F).astype(np.float32) + h2
        return (out * d_sc - dm_mn).reshape(-1)
    if ggml_type == GGML_TYPE_Q6_K:
        nb = numel // 256
        blk_dt = np.dtype([
            ("ql", "u1", (128,)), ("qh", "u1", (64,)),
            ("scales", "i1", (16,)), ("d", "<f2"),
        ])
        blocks = np.frombuffer(raw, dtype=blk_dt, count=nb)
        d = blocks["d"].astype(np.float32)[:, None]         # [nb, 1]
        sc = blocks["scales"].astype(np.float32)            # [nb, 16]
        ql = blocks["ql"].reshape(nb, 2, 64)
        qh = blocks["qh"].reshape(nb, 2, 32)
        out = np.empty((nb, 2, 128), dtype=np.float32)
        for h_idx in range(2):
            ql_lo = ql[:, h_idx, 0:32]
            ql_hi = ql[:, h_idx, 32:64]
            qh_h = qh[:, h_idx, :]
            sc_h = sc[:, h_idx * 8 : (h_idx + 1) * 8]  # [nb, 8]
            q1 = ((ql_lo & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int32) - 32
            q2 = ((ql_hi & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int32) - 32
            q3 = ((ql_lo >> 4)   | (((qh_h >> 4) & 3) << 4)).astype(np.int32) - 32
            q4 = ((ql_hi >> 4)   | (((qh_h >> 6) & 3) << 4)).astype(np.int32) - 32
            # Each 32-elem group uses sc[0..1], sc[2..3], sc[4..5], sc[6..7] (16 elems per scale)
            s1 = np.repeat(sc_h[:, 0:2], 16, axis=1)
            s2 = np.repeat(sc_h[:, 2:4], 16, axis=1)
            s3 = np.repeat(sc_h[:, 4:6], 16, axis=1)
            s4 = np.repeat(sc_h[:, 6:8], 16, axis=1)
            out[:, h_idx, 0:32]   = d * s1 * q1
            out[:, h_idx, 32:64]  = d * s2 * q2
            out[:, h_idx, 64:96]  = d * s3 * q3
            out[:, h_idx, 96:128] = d * s4 * q4
        return out.reshape(-1)
    if ggml_type == GGML_TYPE_IQ2_S:
        from iq_tables import IQ2S_GRID, KMASK_IQ2XS
        nb = numel // 256
        blk_dt = np.dtype([("d", "<f2"), ("qs", "u1", (64,)), ("qh", "u1", (8,)), ("scales", "u1", (8,))])
        blocks = np.frombuffer(raw, dtype=blk_dt, count=nb)
        d = blocks["d"].astype(np.float32)[:, None, None]  # [nb, 1, 1]
        qs = blocks["qs"][:, :32].reshape(nb, 8, 4).astype(np.int32)
        signs = blocks["qs"][:, 32:64].reshape(nb, 8, 4)
        qh = blocks["qh"].astype(np.int32)[:, :, None]  # [nb, 8, 1]
        sc = blocks["scales"]  # [nb, 8]
        db0 = d * (0.5 + (sc & 0x0F).astype(np.float32)[:, :, None]) * 0.25
        db1 = d * (0.5 + (sc >> 4).astype(np.float32)[:, :, None]) * 0.25
        db = np.concatenate([db0, db0, db1, db1], axis=2)  # [nb, 8, 4]
        shifts = np.array([8, 6, 4, 2], dtype=np.int32)[None, None, :]
        g_idx = qs | ((qh << shifts) & 0x300)  # [nb, 8, 4]
        grid_u8 = IQ2S_GRID.view(np.uint8).reshape(1024, 8)
        g_vals = grid_u8[g_idx].astype(np.float32)  # [nb, 8, 4, 8]
        sgn = np.where((signs[:, :, :, None] & KMASK_IQ2XS[None, None, None, :]) != 0, -1.0, 1.0).astype(np.float32)
        return (db[:, :, :, None] * g_vals * sgn).reshape(-1)
    if ggml_type == GGML_TYPE_IQ3_XXS:
        from iq_tables import IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS
        nb = numel // 256
        blk_dt = np.dtype([("d", "<f2"), ("qs", "u1", (96,))])
        blocks = np.frombuffer(raw, dtype=blk_dt, count=nb)
        d = blocks["d"].astype(np.float32)[:, None]  # [nb, 1]
        qs = blocks["qs"][:, :64].reshape(nb, 8, 4, 2)  # [nb, 8, 4, 2]
        aux32 = blocks["qs"][:, 64:96].view("<u4").reshape(nb, 8)  # [nb, 8]
        db = (d * (0.5 + (aux32 >> 28).astype(np.float32)) * 0.5)[:, :, None, None]  # [nb, 8, 1, 1]
        shifts = np.array([0, 7, 14, 21], dtype=np.uint32)[None, None, :]
        sign_idx = ((aux32[:, :, None] >> shifts) & 127).astype(np.int32)  # [nb, 8, 4]
        signs = KSIGNS_IQ2XS[sign_idx]  # [nb, 8, 4]
        grid_u8 = IQ3XXS_GRID.view(np.uint8).reshape(256, 4)
        g1 = grid_u8[qs[:, :, :, 0]].astype(np.float32)  # [nb, 8, 4, 4]
        g2 = grid_u8[qs[:, :, :, 1]].astype(np.float32)  # [nb, 8, 4, 4]
        g_all = np.concatenate([g1, g2], axis=3)  # [nb, 8, 4, 8]
        sgn = np.where((signs[:, :, :, None] & KMASK_IQ2XS[None, None, None, :]) != 0, -1.0, 1.0).astype(np.float32)
        return (db * g_all * sgn).reshape(-1)
    if ggml_type == GGML_TYPE_IQ3_S:
        from iq_tables import IQ3S_GRID, KMASK_IQ2XS
        nb = numel // 256
        blk_dt = np.dtype([
            ("d", "<f2"), ("qs", "u1", (64,)), ("qh", "u1", (8,)),
            ("signs", "u1", (32,)), ("scales", "u1", (4,)),
        ])
        blocks = np.frombuffer(raw, dtype=blk_dt, count=nb)
        d = blocks["d"].astype(np.float32)[:, None]  # [nb, 1]
        sc = blocks["scales"]  # [nb, 4]
        db_lo = d * (1.0 + 2.0 * (sc & 0x0F).astype(np.float32))  # [nb, 4]
        db_hi = d * (1.0 + 2.0 * (sc >> 4).astype(np.float32))    # [nb, 4]
        db = np.stack([db_lo, db_hi], axis=2).reshape(nb, 8, 1, 1)  # [nb, 8, 1, 1]
        qs = blocks["qs"].reshape(nb, 8, 4, 2).astype(np.int32)
        qh = blocks["qh"].astype(np.int32)[:, :, None]  # [nb, 8, 1]
        signs = blocks["signs"].reshape(nb, 8, 4)
        sh1 = np.array([8, 6, 4, 2], dtype=np.int32)[None, None, :]
        sh2 = np.array([7, 5, 3, 1], dtype=np.int32)[None, None, :]
        idx1 = qs[:, :, :, 0] | ((qh << sh1) & 256)
        idx2 = qs[:, :, :, 1] | ((qh << sh2) & 256)
        grid_u8 = IQ3S_GRID.view(np.uint8).reshape(512, 4)
        g1 = grid_u8[idx1].astype(np.float32)
        g2 = grid_u8[idx2].astype(np.float32)
        g_all = np.concatenate([g1, g2], axis=3)  # [nb, 8, 4, 8]
        sgn = np.where((signs[:, :, :, None] & KMASK_IQ2XS[None, None, None, :]) != 0, -1.0, 1.0).astype(np.float32)
        return (db * g_all * sgn).reshape(-1)
    raise NotImplementedError(f"Unsupported GGML tensor type id={ggml_type}")


def _should_quantize_tensor(name: str, shape: list[int], group_size: int) -> bool:
    if len(shape) < 2:
        return False
    if shape[-1] % group_size != 0:
        return False
    # Keep norms, biases, attention sinks, conv1d, SSM small vectors, scales, rope_freqs, and MoE router gates in F32
    keep_f32_substrings = (
        "norm",
        ".bias",
        "attn_sinks",
        "conv1d",
        "ssm_a",
        "ssm_d",
        "ssm_dt",
        "ssm_beta_alpha",
        "ffn_gate_inp",
        "scale",
        "rope_freqs",
    )
    if any(sub in name for sub in keep_f32_substrings):
        return False
    return True


def convert_gguf_to_q4arc(
    in_paths: list[Path],
    out_path: Path,
    mode: str = "q4_g32",
    include_tokenizer: bool = True,
    max_layers: int | None = None,
    skip_mtp: bool = False,
    only_mtp: bool = False,
) -> None:
    if not HAS_NUMPY:
        raise RuntimeError(
            "NumPy is required for GGUF conversion. Run with:\n"
            "  uv run --with numpy python tools/packer/gguf_to_q4arc.py ..."
        )

    meta: dict[str, Any] = {}
    tok_tokens = None
    tok_merges = None
    tok_types = None
    # Each entry: (split_idx, name, row_major_shape, ttype, abs_offset)
    tensor_infos: list[tuple[int, str, list[int], int, int]] = []
    files = [p.open("rb") for p in in_paths]

    try:
        for split_idx, f in enumerate(files):
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file: {in_paths[split_idx]}")
            version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

            split_align = 32
            for _ in range(n_kv):
                key = _read_gguf_str(f)
                (vtype,) = struct.unpack("<I", f.read(4))
                is_tok_arr = (split_idx == 0) and key in (
                    "tokenizer.ggml.tokens",
                    "tokenizer.ggml.merges",
                    "tokenizer.ggml.token_type",
                )
                val = _read_gguf_val(f, vtype, keep_large_arrays=(include_tokenizer and is_tok_arr))
                if key == "general.alignment" and val is not None:
                    split_align = int(val)
                if split_idx == 0:
                    if key == "tokenizer.ggml.tokens":
                        tok_tokens = val
                    elif key == "tokenizer.ggml.merges":
                        tok_merges = val
                    elif key == "tokenizer.ggml.token_type":
                        tok_types = val
                    elif val is not None:
                        meta[key] = val

            split_tensors = []
            for _ in range(n_tensors):
                name = _read_gguf_str(f)
                (n_dims,) = struct.unpack("<I", f.read(4))
                gguf_dims = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
                ttype, offset = struct.unpack("<IQ", f.read(12))
                row_major_shape = list(reversed(gguf_dims))
                split_tensors.append((name, row_major_shape, ttype, offset))

            data_start = align_up(f.tell(), split_align)
            for name, shape, ttype, offset in split_tensors:
                tensor_infos.append((split_idx, name, shape, ttype, data_start + offset))

        group_size = 32 if mode == "q4_g32" else (128 if mode in ("q4_g128", "q4_g128_hq") else 1)
        target_q_dtype = DTYPE_Q4_ARC_G32 if mode == "q4_g32" else DTYPE_Q4_ARC_G128

        arch = str(meta.get("general.architecture", ""))
        trunk_layers = None
        if (skip_mtp or only_mtp) and arch:
            bc = meta.get(f"{arch}.block_count")
            nextn = meta.get(f"{arch}.nextn_predict_layers", 0)
            if isinstance(bc, int) and isinstance(nextn, int) and nextn > 0:
                trunk_layers = bc - nextn

        selected_infos = []
        for info in tensor_infos:
            name = info[1]
            if only_mtp:
                if trunk_layers is None:
                    raise ValueError("--only-mtp requires nextn_predict_layers > 0 in GGUF metadata.")
                if not name.startswith("blk."):
                    continue
                layer_idx = int(name.split(".")[1])
                if layer_idx < trunk_layers:
                    continue
                selected_infos.append(info)
                continue
            if name.startswith("blk."):
                layer_idx = int(name.split(".")[1])
                if max_layers is not None and layer_idx >= max_layers:
                    continue
                if trunk_layers is not None and layer_idx >= trunk_layers:
                    continue
            selected_infos.append(info)

        out_meta = dict(meta)
        out_meta["q4arc.source_gguf"] = in_paths[0].name
        out_meta["q4arc.quant_mode"] = mode
        if max_layers is not None:
            out_meta["q4arc.truncated_layers"] = max_layers

        flags = FLAG_NONE
        if mode == "fp16":
            flags |= FLAG_FP16_VERIFY

        pending_entries: list[tuple[int, str, int, list[int], int, int, int, int]] = []
        tok_payload: bytes | None = None
        if include_tokenizer and tok_tokens is not None:
            tok_obj = {
                "model": meta.get("tokenizer.ggml.model", "gpt2"),
                "pre": meta.get("tokenizer.ggml.pre", ""),
                "bos_token_id": meta.get("tokenizer.ggml.bos_token_id"),
                "eos_token_id": meta.get("tokenizer.ggml.eos_token_id"),
                "eot_token_id": meta.get("tokenizer.ggml.eot_token_id"),
                "padding_token_id": meta.get("tokenizer.ggml.padding_token_id"),
                "add_bos_token": meta.get("tokenizer.ggml.add_bos_token", False),
                "tokens": tok_tokens,
                "token_type": tok_types,
                "merges": tok_merges,
            }
            tok_payload = json.dumps(tok_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            flags |= FLAG_HAS_TOKENIZER

        # Expand merged 3D `ffn_gate_up_exps.weight` ([E, 2*I, K]) into separate `ffn_gate_exps.weight`
        # and `ffn_up_exps.weight` ([E, I, K]) for direct compatibility with fused MoE SYCL kernels.
        expanded_infos: list[tuple[int, str, list[int], int, int, int, int]] = []
        for split_idx, name, shape, ttype, abs_off in selected_infos:
            full_numel = 1
            for d in shape:
                full_numel *= d
            full_gguf_nbytes = _ggml_tensor_nbytes(ttype, full_numel)
            if name.endswith(".ffn_gate_up_exps.weight") and len(shape) == 3 and (shape[1] % 2 == 0):
                half_shape = [shape[0], shape[1] // 2, shape[2]]
                base = name[: -len(".ffn_gate_up_exps.weight")]
                expanded_infos.append((split_idx, base + ".ffn_gate_exps.weight", half_shape, ttype, abs_off, full_gguf_nbytes, 1))
                expanded_infos.append((split_idx, base + ".ffn_up_exps.weight", half_shape, ttype, abs_off, full_gguf_nbytes, 2))
            else:
                expanded_infos.append((split_idx, name, shape, ttype, abs_off, full_gguf_nbytes, 0))

        all_3d_moe_div128 = all(
            (sh[-1] % 128 == 0)
            for _, nm, sh, _, _, _, _ in expanded_infos
            if len(sh) == 3 and "_exps." in nm
        )

        out_specs: list[tuple[str, int, list[int], int]] = []
        for split_idx, name, shape, ttype, abs_off, gguf_nbytes, split_half in expanded_infos:
            numel = 1
            for d in shape:
                numel *= d
            if mode == "q4_g128_hq" and _should_quantize_tensor(name, shape, 32):
                # Mixed-Precision HQ (matches Unsloth UD-Q4_K_XL precision!):
                #   - token_embd.weight -> F16 (0 B GPU VRAM via mmap!)
                #   - 3D MoE routed experts (*_exps.weight) -> Q4_ARC_G128 (or homogeneous Q4_ARC_G32 if any K % 128 != 0)
                #   - All sensitive 2D non-MoE layers (hc_*, attn_*, ssm_out, shexp, ple_*, indexer, output) -> Q8_ARC_G32 (0.2% error!)
                if name == "token_embd.weight":
                    out_dt = DTYPE_F16
                    out_nbytes = numel * 2
                elif len(shape) == 3 and "_exps." in name and all_3d_moe_div128 and (shape[-1] % 128 == 0):
                    out_dt = DTYPE_Q4_ARC_G128
                    sc_off = align_up(numel // 2, ALIGNMENT)
                    out_nbytes = align_up(sc_off + (numel // 128) * 2, ALIGNMENT)
                elif len(shape) == 3 and "_exps." in name and (shape[-1] % 32 == 0):
                    # Homogeneous Q4_ARC_G32 when K is divisible by 32 but not 128 (e.g. GPT-OSS 2880, Nemotron-3-Nano 1856)
                    out_dt = DTYPE_Q4_ARC_G32
                    sc_off = align_up(numel // 2, ALIGNMENT)
                    out_nbytes = align_up(sc_off + (numel // 32) * 2, ALIGNMENT)
                else:
                    out_dt = DTYPE_Q8_ARC_G32
                    sc_off = align_up(numel, ALIGNMENT)
                    out_nbytes = align_up(sc_off + (numel // 32) * 2, ALIGNMENT)
            elif mode in ("q4_g32", "q4_g128") and _should_quantize_tensor(name, shape, group_size):
                out_dt = target_q_dtype
                sc_off = align_up(numel // 2, ALIGNMENT)
                out_nbytes = align_up(sc_off + (numel // group_size) * 2, ALIGNMENT)
            elif mode == "fp16" and _should_quantize_tensor(name, shape, 1):
                out_dt = DTYPE_F16
                out_nbytes = numel * 2
            else:
                out_dt = DTYPE_F32
                out_nbytes = numel * 4

            pending_entries.append((split_idx, name, out_dt, shape, ttype, abs_off, gguf_nbytes, split_half))
            out_specs.append((name, out_dt, shape, out_nbytes))

        if tok_payload is not None:
            out_specs.append(("__tokenizer.json", DTYPE_U8, [len(tok_payload)], len(tok_payload)))

        meta_bytes = json.dumps(out_meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        header_size = 128
        metadata_offset = align_up(header_size, ALIGNMENT)
        tensor_table_offset = align_up(metadata_offset + len(meta_bytes), ALIGNMENT)
        tensor_table_size = len(out_specs) * 128
        data_offset = align_up(tensor_table_offset + tensor_table_size, PAGE_ALIGN)

        entries_blob = bytearray()
        rel_off = 0
        for name, out_dt, shape, out_nbytes in out_specs:
            name_b = name.encode("utf-8")
            assert len(name_b) < 64, f"Tensor name too long: {name}"
            name_padded = name_b + b"\x00" * (64 - len(name_b))
            ndim = len(shape)
            shape4 = shape + [1] * (4 - ndim)
            entries_blob.extend(
                struct.pack(
                    "<64sII4QQQQ",
                    name_padded,
                    out_dt,
                    ndim,
                    shape4[0], shape4[1], shape4[2], shape4[3],
                    rel_off,
                    out_nbytes,
                    0,
                )
            )
            rel_off = align_up(rel_off + out_nbytes, ALIGNMENT)

        data_size = rel_off
        file_size = data_offset + data_size
        header = struct.pack(
            "<8sIIIIQQQQQQQ6Q",
            MAGIC, VERSION, flags, ALIGNMENT, len(out_specs),
            metadata_offset, len(meta_bytes),
            tensor_table_offset, tensor_table_size,
            data_offset, data_size, file_size,
            0, 0, 0, 0, 0, 0,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as out_f:
            out_f.write(header)
            out_f.write(b"\x00" * (metadata_offset - out_f.tell()))
            out_f.write(meta_bytes)
            out_f.write(b"\x00" * (tensor_table_offset - out_f.tell()))
            out_f.write(entries_blob)
            out_f.write(b"\x00" * (data_offset - out_f.tell()))

            for idx, (split_idx, name, out_dt, shape, ttype, abs_off, gguf_nbytes, split_half) in enumerate(pending_entries):
                numel = 1
                for d in shape:
                    numel *= d
                src_f = files[split_idx]
                src_f.seek(abs_off)
                raw = src_f.read(gguf_nbytes)

                # Lossless bit-exact fast path: GGML Q4_0 -> Q4_ARC_G32 (identical block-32 symmetric INT4 + FP16 scale!)
                if ttype == GGML_TYPE_Q4_0 and out_dt == DTYPE_Q4_ARC_G32:
                    blk_dt = np.dtype([("d", "<u2"), ("qs", "u1", (16,))])
                    if split_half in (1, 2):
                        E, I, K = shape
                        blocks = np.frombuffer(raw, dtype=blk_dt, count=E * 2 * I * (K // 32)).reshape(E, 2 * I, K // 32)
                        blocks = blocks[:, :I, :] if split_half == 1 else blocks[:, I:, :]
                    else:
                        blocks = np.frombuffer(raw, dtype=blk_dt, count=numel // 32)
                    qs_bytes = np.ascontiguousarray(blocks["qs"]).tobytes()
                    sc_bytes = np.ascontiguousarray(blocks["d"]).tobytes()
                    qs_pad = align_up(len(qs_bytes), ALIGNMENT) - len(qs_bytes)
                    sc_pad = align_up(len(sc_bytes), ALIGNMENT) - len(sc_bytes)
                    payload = qs_bytes + (b"\x00" * qs_pad) + sc_bytes + (b"\x00" * sc_pad)
                else:
                    if split_half in (1, 2):
                        E, I, K = shape
                        arr_full = _decode_ggml_to_f32_numpy(raw, ttype, E * 2 * I * K).reshape(E, 2 * I, K)
                        arr_f32 = np.ascontiguousarray(arr_full[:, :I, :] if split_half == 1 else arr_full[:, I:, :]).reshape(-1)
                    else:
                        arr_f32 = _decode_ggml_to_f32_numpy(raw, ttype, numel)

                    if out_dt == DTYPE_Q4_ARC_G32:
                        payload = quantize_q4_arc_numpy(arr_f32, 32)
                    elif out_dt == DTYPE_Q4_ARC_G128:
                        payload = quantize_q4_arc_numpy(arr_f32, 128)
                    elif out_dt == DTYPE_Q8_ARC_G32:
                        payload = quantize_q8_arc_numpy(arr_f32, 32)
                    elif out_dt == DTYPE_F16:
                        payload = arr_f32.astype(np.float16).tobytes()
                    else:
                        payload = arr_f32.astype(np.float32).tobytes()

                out_f.write(payload)
                pad = align_up(len(payload), ALIGNMENT) - len(payload)
                if pad:
                    out_f.write(b"\x00" * pad)

                if (idx + 1) % 50 == 0 or (idx + 1) == len(pending_entries):
                    print(f"[packer] Packed {idx + 1}/{len(pending_entries)} tensors ({name})", flush=True)

            if tok_payload is not None:
                out_f.write(tok_payload)
                pad = align_up(len(tok_payload), ALIGNMENT) - len(tok_payload)
                if pad:
                    out_f.write(b"\x00" * pad)

            assert out_f.tell() == file_size
    finally:
        for f in files:
            f.close()

    print(f"[packer] Done: '{out_path}' ({file_size / (1024**3):.3f} GiB, {len(out_specs)} tensors)")


def main() -> int:
    parser = argparse.ArgumentParser(description="GGUF to .q4arc offline packer for Intel Arc SYCL")
    parser.add_argument("--input", type=Path, nargs="+", help="Input .gguf model path(s) (supports multi-split)")
    parser.add_argument("--output", type=Path, required=True, help="Output .q4arc path")
    parser.add_argument("--mode", choices=["q4_g32", "q4_g128", "q4_g128_hq", "fp16"], default="q4_g32")
    parser.add_argument("--no-tokenizer", action="store_true", help="Do not embed tokenizer blob")
    parser.add_argument("--max-layers", type=int, default=None, help="Keep only first N transformer blocks")
    parser.add_argument("--skip-mtp", action="store_true", help="Skip trailing MTP NextN draft block(s)")
    parser.add_argument("--only-mtp", action="store_true", help="Extract ONLY trailing MTP NextN draft block(s) into a .q4mtp sidecar")
    parser.add_argument(
        "--generate-test-fixture",
        action="store_true",
        help="Generate synthetic deterministic .q4arc fixture for CTest",
    )
    args = parser.parse_args()

    if args.generate_test_fixture:
        generate_test_fixture(args.output)
        return 0

    if not args.input:
        parser.error("--input is required unless --generate-test-fixture is set.")

    convert_gguf_to_q4arc(
        in_paths=args.input,
        out_path=args.output,
        mode=args.mode,
        include_tokenizer=not args.no_tokenizer,
        max_layers=args.max_layers,
        skip_mtp=args.skip_mtp,
        only_mtp=args.only_mtp,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
