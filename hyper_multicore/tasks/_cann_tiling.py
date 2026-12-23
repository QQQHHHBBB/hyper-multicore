# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Call registered CANN matrix tilers from the eager task builder."""

from contextlib import contextmanager
import ctypes
from functools import lru_cache
from hashlib import sha1
from importlib import import_module
import json
import os
import struct
from threading import RLock


_OP = "QuantBatchMatmulV3"
_COMPILE_INFO = b"{}"
_COMPILE_INFO_HASH = sha1(_COMPILE_INFO).hexdigest().encode()
_RUN_INFO_BYTES = 64 * 1024


class _CompileTiler:
    """Compile and reuse a CANN tiling entry under one platform context."""
    def __init__(self, compile_tiling):
        self.compile = compile_tiling
        self.registered = False

    def tile(self, tbe, inputs, output, attrs, options):
        """Run a tiling callback with the required CANN compile context."""
        if not self.registered:
            # Let TBE register built-in and custom OPP libraries in its usual order.
            result = tbe.do_op_tiling(_OP, {}, inputs, [output], attrs=attrs)
            self.registered = True
            return result

        run_info = ctypes.create_string_buffer(_RUN_INFO_BYTES)
        status = json.loads(self.compile(
            _OP.encode(), _COMPILE_INFO, _COMPILE_INFO_HASH,
            json.dumps(inputs).encode(), json.dumps([output]).encode(), json.dumps(attrs).encode(),
            run_info, ctypes.sizeof(run_info), None, json.dumps(options).encode(),
        ))
        if status["ret_code"]:
            raise RuntimeError(f"CANN {_OP} tiling failed: {status['error_messages']}")
        result = json.loads(run_info.value)
        result["tiling_data"] = bytes.fromhex(result["tiling_data"])
        return result


@lru_cache(maxsize=1)
def _compile_tiler(opp_path, custom_opp_path):
    """Cache a tiler by the operator search paths."""
    del opp_path, custom_opp_path  # Include the paths only in the cache key.
    try:
        compile_tiling = ctypes.CDLL("libregister.so").DoOpTilingForCompile
    except (OSError, AttributeError):
        return None
    compile_tiling.argtypes = (
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_char_p,
    )
    compile_tiling.restype = ctypes.c_char_p
    return _CompileTiler(compile_tiling)


@lru_cache(maxsize=1)
def _tbe_build_config():
    """Locate CANN's default and scoped build config readers."""
    try:
        api = import_module("tbe.common.buildcfg")
        context = import_module("tbe.common.buildcfg.ascend").AscendPassContext
        return api.get_current_build_config, api.get_default_build_config, context.current
    except (ImportError, AttributeError):
        return None


def _deterministic_config(tbe):
    """Reuse the default config reader when the actual pass config is empty."""
    get_config = tbe.get_current_build_config
    readers = _tbe_build_config()
    if readers is not None:
        current, default, pass_context = readers
        if get_config is current and len(pass_context().config) == 0:
            # The CANN current reader copies its default dict and looks up the
            # value whenever there is no scoped configuration.
            get_config = default
    return get_config("enable_deterministic_mode"), get_config("deterministic_level")


def _eager_options(tbe):
    """Prepare tiling options for a concrete eager launch."""
    try:
        # Graph attributes and the tuning bank are handled by TBE's Python entry.
        # pylint: disable-next=protected-access
        if (tbe._RT_BANK_CACHE or tbe.get_op_context() is not None
                or isinstance(tbe.op_context.get_context(), tbe.OpContext)):
            return None
        deterministic, level = _deterministic_config(tbe)
    except AttributeError:
        return None
    try:
        level = int(str(level).strip())
    except ValueError:
        level = 0
    return {"op_name": "", "deterministic": deterministic, "deterministic_level": level}


def tiling_cache_context() -> tuple[str | None, str | None, bool | int | str | None, int] | None:
    """Identify the eager tiler's mutable inputs, or decline to cache a graph/bank result."""
    try:
        tbe = import_module("tbe.common.utils.op_tiling")
    except ImportError:
        return None
    options = _eager_options(tbe)
    if options is None:
        return None
    return (os.getenv("ASCEND_OPP_PATH"), os.getenv("ASCEND_CUSTOM_OPP_PATH"),
            options["deterministic"], options["deterministic_level"])


def quant_batch_matmul_tiling(inputs, output, attrs):
    """Resolve a Dense MXFP8 tiling while the caller holds the compile platform lock.

    The BMM builder supplies tensor shapes without constants and integer/boolean
    attributes, so TBE preprocessing leaves these descriptors intact.
    """
    tbe = import_module("tbe.common.utils.op_tiling")
    options = _eager_options(tbe)
    if options is not None:
        tiler = _compile_tiler(os.getenv("ASCEND_OPP_PATH"), os.getenv("ASCEND_CUSTOM_OPP_PATH"))
        if tiler is not None:
            return tiler.tile(tbe, inputs, output, attrs, options)
    return tbe.do_op_tiling(_OP, {}, inputs, [output], attrs=attrs)


_PLATFORM_LOCK = RLock()


@contextmanager
def compile_platform(device, cubes):
    """Read platform attributes lazily from the active NPU."""
    # Keep CANN and Torch imports lazy for CPU-only planning.
    import torch  # pylint: disable=import-outside-toplevel
    from tbe.common import platform  # pylint: disable=import-outside-toplevel

    with _PLATFORM_LOCK, torch.npu.device(device):
        # The TBE compile platform is process-wide, separate from the runtime device.
        current = tuple(platform.get_soc_spec(name) for name in ("SOC_VERSION", "AICORE_TYPE", "CORE_NUM"))
        target = (torch.npu.get_device_name(device), "AiCore", cubes)
        if target == current:
            yield
            return
        try:
            platform.set_current_compile_soc_info(*target)
            yield
        finally:
            platform.set_current_compile_soc_info(*current)


@lru_cache(maxsize=256)
def bf16_matmul_tile(m, n, k, layout, device, cubes, context):
    """Cache only immutable tiles, including a rejected template, across layers."""
    if context is None or context != tiling_cache_context():
        raise RuntimeError("CANN tiling requires the current eager compile context")
    with compile_platform(device, cubes):
        return _full_k_tile(_bf16_tiling(m, n, k, layout), m, n, k, layout, cubes)


def _bf16_tiling(m, n, k, layout):
    tbe = import_module("tbe.common.utils.op_tiling")
    ta, tb = layout[0] == "T", layout[1] == "T"

    def tensor(shape):
        return dict(shape=shape, ori_shape=shape, format="ND", ori_format="ND", dtype="bfloat16")

    inputs = [tensor((k, m) if ta else (m, k)), tensor((n, k) if tb else (k, n)), None, None]
    attrs = [dict(name=name, dtype=dtype, value=value) for name, dtype, value in (
        ("transpose_x1", "bool", ta), ("transpose_x2", "bool", tb),
        ("offset_x", "int", 0), ("enable_hf32", "int", 1),
    )]
    return tbe.do_op_tiling("MatMulV3", {}, inputs, [tensor((m, n))], attrs=attrs)


def _full_k_tile(result, m, n, k, layout, cubes):
    # arch35 MatMulV3BasicTilingData. Stream-K, separate reductions and alternate
    # template ABIs cannot be replayed by a full-K Blaze worker.
    data = result["tiling_data"]
    if (result["tiling_key"] != {"NN": 2, "NT": 66, "TN": 18}[layout] or len(data) != 92
            or result["block_dim"] != cubes or any(result["workspaces"]) or result["schedule_mode"] != 0):
        return None
    fields = struct.unpack_from("<11I", data)
    if fields[:4] != (cubes, m, n, k) or fields[10] != k:
        return None
    return fields[7:10]


@lru_cache(maxsize=128)
def bf16_stream_k(m, n, k, layout, device, cubes, context):
    """Use the launch's eager context as part of the immutable cache key."""
    if context is None:
        raise RuntimeError("BF16 Stream-K requires an eager TBE compile context")
    if context != tiling_cache_context():
        raise RuntimeError("CANN tiling context changed. Prepare sequence metadata again")
    with compile_platform(device, cubes):
        return _stream_k_tile(_bf16_tiling(m, n, k, layout), m, n, k, layout, cubes)


def _stream_k_tile(result, m, n, k, layout, cubes):
    # arch35 basic Stream-K with FP32 partials and a BF16 epilogue. Other
    # templates and mixed data-parallel waves keep the existing full-K path.
    data = result["tiling_data"]
    workspace = cubes * 256 * 256 * 4
    if (layout not in ("NT", "TN") or result["tiling_key"] != {"NT": 4162, "TN": 4114}[layout]
            or len(data) != 92 or result["block_dim"] != cubes or result["schedule_mode"] != 1
            or list(result["workspaces"]) != [workspace]):
        return None
    values = struct.unpack_from("<17I4BI", data)
    bm, bn, bk, sk = values[7:11]
    if (values[:6] != (cubes, m, n, k, bm, bn) or values[17:21] != (0, 2, 1, 1)
            or not 0 < sk < k or min(bm, bn, bk, values[6]) <= 0 or max(bm, bn) > 256):
        return None
    blocks = ((m + bm - 1) // bm) * ((n + bn - 1) // bn) * ((k + sk - 1) // sk)
    # Limit each BF16 L1 operand to 64 KiB. A larger NT panel can
    # corrupt partials with the embedded arch35 copy path. Preserve the
    # native K partition and L0 loop. Do not round a residual K slice.
    if (blocks > cubes or k % sk or sk % bk or bm % 16 or bn % 16 or bk % 16
            or values[6] % bk or values[21] > 3):
        return None
    kl1 = min(values[6], 32768 // max(bm, bn) // bk * bk)
    if not kl1 or sk % kl1:
        return None
    return struct.pack("<8I", m, n, k, bm, bn, bk, sk, kl1), values[21], workspace
