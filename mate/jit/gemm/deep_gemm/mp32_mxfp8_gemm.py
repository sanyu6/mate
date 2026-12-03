import functools
import os
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch
from jinja2 import Environment, FileSystemLoader

from mate.jit.env import MusaArch as Arch

from ... import env as jit_env
from ...core import JitSpec, gen_jit_spec
from ...cpp_ext import get_mudnn_ldflags
from ...utils import EXPORT_FUNC, TVM_HEADER, dtype_torch2mutlass_map
from .deep_gemm_utils import DEEP_GEMM_CUDA_FLAGS
from mate.jit.gemm.deep_gemm.heuristics import legacy, select_gemm_config
from mate.jit.gemm.deep_gemm.heuristics.mp32 import (
    MP32_MXFP8_CTA_BY_SHAPE,
    MP32ArchSpec,
    get_mxfp8_preset,
)
from mate.jit.gemm.deep_gemm.heuristics.config import (
    Layout,
    Mp32ScaleLoadConfig,
    Mp32TileKPartition,
    Mp32TmeLoadConfig,
)

# Re-export configuration types and constants used by the public wrappers.
from mate.jit.gemm.deep_gemm.heuristics.config import (
    GEMM_TYPE_NORMAL as GEMM_TYPE_NORMAL,
    GEMM_TYPE_BATCHED as GEMM_TYPE_BATCHED,
    GEMM_TYPE_M_GROUPED_CONTIGUOUS as GEMM_TYPE_M_GROUPED_CONTIGUOUS,
    GEMM_TYPE_M_GROUPED_CONTIGUOUS_PSUM as GEMM_TYPE_M_GROUPED_CONTIGUOUS_PSUM,
    GEMM_TYPE_M_GROUPED_MASKED as GEMM_TYPE_M_GROUPED_MASKED,
    FP8_SCALE_ACCUMULATION_MODE_AUTO as FP8_SCALE_ACCUMULATION_MODE_AUTO,
    FP8_SCALE_ACCUMULATION_MODE_ITERATIVE as FP8_SCALE_ACCUMULATION_MODE_ITERATIVE,
    FP8_SCALE_ACCUMULATION_MODE_DUAL_BUFFER as FP8_SCALE_ACCUMULATION_MODE_DUAL_BUFFER,
    DEEP_GEMM_EPILOGUE_GEMM as DEEP_GEMM_EPILOGUE_GEMM,
    DEEP_GEMM_EPILOGUE_HEAD_SPLITS as DEEP_GEMM_EPILOGUE_HEAD_SPLITS,
    DEEP_GEMM_EPILOGUE_QUANTIZE as DEEP_GEMM_EPILOGUE_QUANTIZE,
    GemmDesc as GemmDesc,
    GemmJitConfig as GemmJitConfig,
    DeepGemmGemmKernelConfig as DeepGemmGemmKernelConfig,
)

dtype_torch2mutlass_map.setdefault(torch.float8_e4m3fn, "mutlass::float_e4m3_t")

TVM_DTYPE_FP16 = "dl_float16"
TVM_DTYPE_BF16 = "dl_bfloat16"
TVM_DTYPE_FP32 = "dl_float32"
TVM_DTYPE_FP8_E4M3FN = "dl_float8_e4m3fn"
TVM_DTYPE_FP8_E5M2 = "dl_float8_e5m2"
TVM_DTYPE_INT8 = "dl_int8"
_FP8_DTYPES = {
    "e4m3": (torch.float8_e4m3fn, TVM_DTYPE_FP8_E4M3FN),
    "e5m2": (torch.float8_e5m2, TVM_DTYPE_FP8_E5M2),
}


DEEP_GEMM_GEMM_EXTRA_CFLAGS = [
    "-O3",
    "-Wno-switch-bool",
]

DEEP_GEMM_GEMM_EXTRA_CUDA_CFLAGS = list(DEEP_GEMM_CUDA_FLAGS) + [
    "-fno-signed-zeros",
]

DEEP_GEMM_FP8_FP4_EXTRA_CUDA_CFLAGS = [
    "-Od3",
    "-DNDEBUG",
    "-fno-strict-aliasing",
    "-std=c++17",
    "-mno-mtgpu-linktime-metadata-fixup",
    "-mllvm",
    "-mtgpu-load-store-opt=true",
    "-mllvm",
    "-mtgpu-enchanced-minreg-schedule=false",
    "-mllvm",
    "-mtgpu-enable-two-pass-scheduling=true",
    "-mllvm",
    "-mtgpu-sqmma-input-guard=2",
    "-mllvm",
    "-mtgpu-diag-cvt-raw-latency=12",
    "-mllvm",
    "-mtgpu-diag-cvt-stage-mask=2",
    "-mllvm",
    "-mtgpu-use-int-for-fop-moves=true",
]


DEEP_GEMM_TEMPLATE_ENV = Environment(
    loader=FileSystemLoader(
        (jit_env.MATE_TEMPLATE_DIR / "gemm" / "deep_gemm").as_posix()
    ),
    keep_trailing_newline=True,
)


_16BIT_DTYPES = {
    "bf16": (torch.bfloat16, TVM_DTYPE_BF16),
    "fp16": (torch.float16, TVM_DTYPE_FP16),
}
_OUTPUT_DTYPES = {**_16BIT_DTYPES, "fp32": (torch.float32, TVM_DTYPE_FP32)}
_QUANT_OUTPUT_DTYPES = {
    "e2m1": (torch.int8, TVM_DTYPE_INT8),
    **_FP8_DTYPES,
}
_QUANT_OUTPUT_ELEMENT_TYPES = {
    "e2m1": "mutlass::float_e2m1_t",
    "e4m3": "mutlass::float_e4m3_t",
    "e5m2": "mutlass::float_e5m2_t",
}
_QUANT_SCALE_ELEMENT_TYPES = {
    "ue8m0": "mutlass::float_ue8m0_t",
    "ue4m3": "mutlass::float_e4m3_t",
}
_OUTPUT_DTYPE_NAMES = {dtype: name for name, (dtype, _) in _OUTPUT_DTYPES.items()}
_SUPPORTED_KINDS = (*_16BIT_DTYPES, "fp8", "fp4", "mtfp4", "fp8_fp4")
_SUPPORTED_GEMM_TYPES = (
    GEMM_TYPE_NORMAL,
    GEMM_TYPE_BATCHED,
    GEMM_TYPE_M_GROUPED_CONTIGUOUS,
    GEMM_TYPE_M_GROUPED_CONTIGUOUS_PSUM,
    GEMM_TYPE_M_GROUPED_MASKED,
)
_SUPPORTED_MAJOR_B_MODES = ("K", "N")

_FP8_SCALE_ACCUMULATION_MODES = (
    FP8_SCALE_ACCUMULATION_MODE_ITERATIVE,
    FP8_SCALE_ACCUMULATION_MODE_DUAL_BUFFER,
)
_FP8_SCALE_ACCUMULATION_MODE_ALIASES = {
    FP8_SCALE_ACCUMULATION_MODE_AUTO: FP8_SCALE_ACCUMULATION_MODE_AUTO,
    FP8_SCALE_ACCUMULATION_MODE_ITERATIVE: FP8_SCALE_ACCUMULATION_MODE_ITERATIVE,
    "iter": FP8_SCALE_ACCUMULATION_MODE_ITERATIVE,
    FP8_SCALE_ACCUMULATION_MODE_DUAL_BUFFER: FP8_SCALE_ACCUMULATION_MODE_DUAL_BUFFER,
    "dual_buffer": FP8_SCALE_ACCUMULATION_MODE_DUAL_BUFFER,
    "dual-buffer": FP8_SCALE_ACCUMULATION_MODE_DUAL_BUFFER,
    "2buffer": FP8_SCALE_ACCUMULATION_MODE_DUAL_BUFFER,
    "two_buffer": FP8_SCALE_ACCUMULATION_MODE_DUAL_BUFFER,
    "twobuffer": FP8_SCALE_ACCUMULATION_MODE_DUAL_BUFFER,
}
_FP8_SCALE_ACCUMULATION_MODE_CPP = {
    FP8_SCALE_ACCUMULATION_MODE_ITERATIVE: ("mate::deep_gemm::ScaleMode::Iterative"),
    FP8_SCALE_ACCUMULATION_MODE_DUAL_BUFFER: ("mate::deep_gemm::ScaleMode::DualBuffer"),
}
_FP8_SCALE_ACCUMULATION_MODE_ENV = "MATE_DEEP_GEMM_FP8_SCALE_ACCUM_MODE"

_MP32_TILE_SCHEDULER_TAGS = {
    "direct_n": "mate::deep_gemm::Mp32BlockScaledDirectN",
    "direct_mn": "mate::deep_gemm::Mp32BlockScaledDirectMN",
    "persistent_m1": "mate::deep_gemm::Mp32BlockScaledPersistentMGroup<1>",
    "persistent_m2": "mate::deep_gemm::Mp32BlockScaledPersistentMGroup<2>",
    "persistent_m4": "mate::deep_gemm::Mp32BlockScaledPersistentMGroup<4>",
}

_DEEP_GEMM_EPILOGUES = (
    DEEP_GEMM_EPILOGUE_GEMM,
    DEEP_GEMM_EPILOGUE_HEAD_SPLITS,
    DEEP_GEMM_EPILOGUE_QUANTIZE,
)


def deep_gemm_gemm_extra_include_paths() -> list[Path]:
    return [
        jit_env.MATE_INCLUDE_DIR,
        jit_env.MATE_CSRC_DIR,
        jit_env.MUTLASS_INCLUDE_DIR,
        jit_env.MUTLASS_INCLUDE_DIR.parent / "tools" / "util" / "include",
        jit_env.MUTLASS_INCLUDE_DIR.parent / "experimental" / "fmha",
    ]


def get_deep_gemm_gemm_template(name: str):
    return DEEP_GEMM_TEMPLATE_ENV.get_template(name)


def _generated_source_path(dispatch_name: str, arch: Arch) -> Path:
    return (
        jit_env.resolve_musa_generated_dir(arch) / "deep_gemm" / f"{dispatch_name}.mu"
    )


def _deep_gemm_gemm_op_name(gemm_type: str, kind: str) -> str:
    if gemm_type == GEMM_TYPE_NORMAL:
        return f"deep_gemm_gemm_{kind}_gemm_nt"
    if gemm_type == GEMM_TYPE_BATCHED:
        return f"deep_gemm_gemm_{kind}_bmm"
    if gemm_type == GEMM_TYPE_M_GROUPED_CONTIGUOUS_PSUM:
        return f"deep_gemm_gemm_{kind}_m_grouped_contiguous_psum"
    if gemm_type == GEMM_TYPE_M_GROUPED_CONTIGUOUS:
        return f"deep_gemm_gemm_{kind}_m_grouped_contiguous"
    if gemm_type == GEMM_TYPE_M_GROUPED_MASKED:
        return f"deep_gemm_gemm_{kind}_m_grouped_masked"
    raise ValueError(f"Unsupported DeepGEMM GEMM type: {gemm_type}")


def _deep_gemm_gemm_func_name(config: DeepGemmGemmKernelConfig) -> str:
    return _deep_gemm_gemm_op_name(config.gemm_type, config.kind)


def _default_num_mma_warp_squads(config: DeepGemmGemmKernelConfig) -> Optional[int]:
    configs = legacy.DEEP_GEMM_CONFIGS
    if config.arch == "3.2" and config.kind != "fp8_fp4":
        if config.kind in _16BIT_DTYPES:
            configs = legacy.DEEP_GEMM_MP32_16BIT_CONFIGS
        elif config.kind == "fp8":
            configs = legacy.DEEP_GEMM_MP32_FP8_CONFIGS
        else:
            configs = legacy.DEEP_GEMM_MP32_FP4_CONFIGS
    for jit_config in configs:
        if (
            jit_config.tile_m == config.tile_m
            and jit_config.tile_n == config.tile_n
            and jit_config.stages == config.stages
        ):
            return jit_config.num_mma_warp_squads
    return None


def deep_gemm_gemm_dispatch_name(config: DeepGemmGemmKernelConfig) -> str:
    suffix = f"{config.tile_m}x{config.tile_n}x{config.tile_k}_{config.stages}stages"
    if (config.scale_recipe_a, config.scale_recipe_b) != ((1, 32), (1, 32)):
        suffix += "_sf" + "_".join(
            f"{mn}x{k}" for mn, k in (config.scale_recipe_a, config.scale_recipe_b)
        )
    default_wgs = _default_num_mma_warp_squads(config)
    if default_wgs != config.num_mma_warp_squads:
        suffix += f"_{config.num_mma_warp_squads}wgs"
    if config.epilogue == DEEP_GEMM_EPILOGUE_QUANTIZE:
        suffix += f"_quantize_{config.dtype_d}_{config.output_scale_format}_n32"
    if config.epilogue == DEEP_GEMM_EPILOGUE_HEAD_SPLITS:
        left, mid, right = config.head_splits
        suffix += f"_headsplits{left}x{mid}x{right}"
    if config.kind in ("fp8", "fp4", "mtfp4"):
        gran_n = 1 if config.arch == "3.2" else config.quant_tile
        suffix += f"_quant1x{gran_n}x{config.quant_tile}"
        if config.arch == "3.2":
            suffix += f"_{config.dtype_a}_{config.dtype_b}"
        if config.scale_accumulation_mode == FP8_SCALE_ACCUMULATION_MODE_DUAL_BUFFER:
            suffix += "_dualbuffer"
    if config.kind == "fp8_fp4" and (config.dtype_a, config.dtype_b) != (
        "e4m3",
        "e2m1",
    ):
        suffix += f"_{config.dtype_a}_{config.dtype_b}"
    if config.major_a_mode == "M":
        suffix += "_amajor_m"
    if config.major_b_mode == "N":
        suffix += "_bmajor_n"
    if config.dtype_d != "bf16":
        suffix += f"_out_{config.dtype_d}"
    if config.arch != "3.1" and config.kind != "fp8_fp4":
        _a = Arch.parse(config.arch); suffix += f"_mp{_a.major}{_a.minor}"
    if config.instruction_m or config.instruction_n:
        suffix += f"_mma{config.instruction_m}x{config.instruction_n}x{config.tile_k}"
    if config.schedule == "pingpong":
        suffix += "_pingpong"
    if config.use_tme_epilogue:
        suffix += "_tme"
    elif config.lsu_store_elements == 8:
        suffix += f"_lsu_{config.dtype_d}x8_n{config.static_problem_n}"
    elif config.lsu_store_elements == 32:
        suffix += f"_permute_n_bf16x32_n{config.static_problem_n}"
    if config.static_problem_m and not config.fixed_problem_k:
        suffix += f"_m{config.static_problem_m}"
    if config.scale_load != Mp32ScaleLoadConfig():
        scales = config.scale_load
        modes = (
            scales.policy
            if scales.policy_b is None
            else f"a_{scales.policy}_b_{scales.policy_b}"
        )
        suffix += f"_scales_{modes}_k{scales.k_tiles}"
    if config.tme_load.k_tiles:
        suffix += (
            f"_tme_k{config.tme_load.k_tiles}_unroll{config.tme_load.tiles_per_group}"
        )
    if config.tile_k_partition.slices > 1:
        suffix += f"_kslices{config.tile_k_partition.slices}_reducers{config.tile_k_partition.reducers}"
        if config.lsu_store_elements == 1 and config.static_problem_n:
            suffix += f"_n{config.static_problem_n}"
    if config.tme_b_outer_cache_hint == "none":
        suffix += "_tme_b_outer_none"
    if config.grid_mode != "persistent":
        suffix += f"_grid_{config.grid_mode}"
    if config.static_problem_shape is not None:
        m, n, k = config.static_problem_shape
        suffix += f"_mnk{m}x{n}x{k}"
    return f"mate_jit_{_deep_gemm_gemm_func_name(config)}_{suffix}"


def _deep_gemm_gemm_config_dict(
    config: DeepGemmGemmKernelConfig,
) -> dict[str, object]:
    _validate_deep_gemm_gemm_kernel_config(config)
    if config.epilogue == DEEP_GEMM_EPILOGUE_QUANTIZE:
        _, output_ffi_dtype = _QUANT_OUTPUT_DTYPES[config.dtype_d]
        element_d = _QUANT_OUTPUT_ELEMENT_TYPES[config.dtype_d]
    else:
        output_dtype, output_ffi_dtype = _OUTPUT_DTYPES[config.dtype_d]
        element_d = dtype_torch2mutlass_map[output_dtype]
    render_config: dict[str, object] = {
        "arch": config.arch,
        "dtype_a": config.dtype_a,
        "dtype_b": config.dtype_b,
        "dtype_d": config.dtype_d,
        "element_d": element_d,
        "scale_recipe_a": config.scale_recipe_a,
        "scale_recipe_b": config.scale_recipe_b,
        "tvm_dtype_d": output_ffi_dtype,
        "kind": config.kind,
        "gemm_type": config.gemm_type,
        "tile_m": config.tile_m,
        "tile_n": config.tile_n,
        "tile_k": config.tile_k,
        "stages": config.stages,
        "num_mma_warp_squads": config.num_mma_warp_squads,
        "schedule": config.schedule,
        "use_tme_epilogue": config.use_tme_epilogue,
        "grid_mode": config.grid_mode,
        "epilogue": config.epilogue,
        "major_a_mode": config.major_a_mode,
        "a_major_m": "true" if config.major_a_mode == "M" else "false",
        "major_b_mode": config.major_b_mode,
        "b_major_n": "true" if config.major_b_mode == "N" else "false",
    }
    if config.epilogue == DEEP_GEMM_EPILOGUE_HEAD_SPLITS:
        left, mid, right = config.head_splits
        render_config.update(
            epilogue_type=(
                f"mate::deep_gemm::EpilogueHeadSplits<{left}, {mid}, {right}>"
            ),
            head_left=left,
            head_mid=mid,
            head_right=right,
        )
    else:
        render_config.update(
            epilogue_type="mate::deep_gemm::EpilogueGemm",
            head_left=0,
            head_mid=0,
            head_right=0,
        )
    if config.epilogue == DEEP_GEMM_EPILOGUE_QUANTIZE:
        render_config.update(
            epilogue_type=(
                f"mate::deep_gemm::EpilogueQuantize<{element_d}, "
                f"{_QUANT_SCALE_ELEMENT_TYPES[config.output_scale_format]}, 32>"
            ),
        )
    if config.kind in _16BIT_DTYPES:
        torch_dtype, tvm_dtype = _16BIT_DTYPES[config.kind]
        render_config.update(
            element_a=dtype_torch2mutlass_map[torch_dtype],
            element_b=dtype_torch2mutlass_map[torch_dtype],
            tvm_dtype_a=tvm_dtype,
            tvm_dtype_b=tvm_dtype,
        )
    elif config.kind in ("fp4", "mtfp4"):
        element = (
            "mutlass::mt_float4_t<mutlass::float_e2m1_t>"
            if config.kind == "mtfp4"
            else "mutlass::mx_float4_t<mutlass::float_e2m1_t>"
        )
        render_config.update(
            element_a=element,
            element_b=element,
            tvm_dtype_a=TVM_DTYPE_INT8,
            tvm_dtype_b=TVM_DTYPE_INT8,
        )
    elif config.kind == "fp8_fp4":
        for side, dtype in (("a", config.dtype_a), ("b", config.dtype_b)):
            if dtype == "e2m1":
                element, tvm_dtype = (
                    "mutlass::mx_float4_t<mutlass::float_e2m1_t>",
                    TVM_DTYPE_INT8,
                )
            else:
                torch_dtype, tvm_dtype = _FP8_DTYPES[dtype]
                element = (
                    f"mutlass::mx_float8_t<{dtype_torch2mutlass_map[torch_dtype]}>"
                )
            render_config[f"element_{side}"] = element
            render_config[f"tvm_dtype_{side}"] = tvm_dtype
    elif config.kind == "fp8":
        render_config.update(
            quant_tile=config.quant_tile,
            scale_accumulation_mode=config.scale_accumulation_mode,
            scale_accumulation_mode_cpp=_FP8_SCALE_ACCUMULATION_MODE_CPP[
                config.scale_accumulation_mode
            ],
            element_a=dtype_torch2mutlass_map[_FP8_DTYPES[config.dtype_a][0]],
            element_b=dtype_torch2mutlass_map[_FP8_DTYPES[config.dtype_b][0]],
            tvm_dtype_a=_FP8_DTYPES[config.dtype_a][1],
            tvm_dtype_b=_FP8_DTYPES[config.dtype_b][1],
        )
        if config.arch == "3.2":
            render_config["element_a"] = (
                f"mutlass::mx_float8_t<{render_config['element_a']}>"
            )
            render_config["element_b"] = (
                f"mutlass::mx_float8_t<{render_config['element_b']}>"
            )
    if config.arch == "3.2":
        if config.kind in _16BIT_DTYPES:
            kernel_header = "mp32_gemm.hpp"
            kernel_type = "Mp32Gemm"
        elif config.kind == "fp8_fp4":
            kernel_header = "mp32_block_scaled_mixed_gemm.hpp"
            kernel_type = "Mp32BlockScaledMixedGemm"
        else:
            kernel_header = "mp32_block_scaled_gemm.hpp"
            kernel_type = "Mp32BlockScaledKernel"
            render_config["instruction_m"] = config.instruction_m
            render_config["instruction_n"] = config.instruction_n
            store = "RegisterToGlobalElementwise"
            if config.use_tme_epilogue:
                store = "Tme"
            elif config.lsu_store_elements in (8, 32):
                store = "LsuBf16x8" if config.lsu_store_elements == 8 else "PermuteN"
            if config.tile_k_partition.slices > 1:
                kernel_header = "mp32_block_scaled_gemm_slice.hpp"
                kernel_type = "Mp32BlockScaledSliceKernel"
                layout = Layout(
                    config.tile_m,
                    config.tile_n,
                    config.tile_k,
                    instruction_m=config.instruction_m or None,
                    instruction_n=config.instruction_n or None,
                )
                instruction_m, instruction_n, _ = layout.mp32_instruction_shape()
                render_config["atom_layout_mnk"] = (
                    config.tile_m // instruction_m,
                    config.tile_n // instruction_n,
                    config.tile_k_partition.slices,
                )
                render_config["reducers"] = config.tile_k_partition.reducers
            if (
                config.lsu_store_elements in (8, 32)
                or config.tile_k_partition.slices > 1
                or config.fixed_problem_k
            ):
                render_config["static_problem_n"] = config.static_problem_n
                render_config["static_problem_m"] = config.static_problem_m
            render_config["block_scaled_store"] = (
                f"mate::deep_gemm::Mp32BlockScaledStore::{store}"
            )
            render_config["lsu_store_elements"] = config.lsu_store_elements
            render_config["tme_b_outer_cache_hint"] = config.tme_b_outer_cache_hint
            render_config["grid_shape_fn"] = "get_grid_shape"
            if config.grid_mode != "persistent":
                render_config["tile_scheduler_tag"] = _MP32_TILE_SCHEDULER_TAGS[
                    config.grid_mode
                ]
            if config.scale_load != Mp32ScaleLoadConfig():
                scales = config.scale_load
                render_config["scale_load"] = asdict(scales)
                modes = {
                    "double_buffered": "mate::deep_gemm::Mp32ScaleLoad::DoubleBuffered",
                    "preload_all": "mate::deep_gemm::Mp32ScaleLoad::PreloadAll",
                }
                operands = modes[scales.policy]
                if scales.policy_b is not None:
                    operands += f", {modes[scales.policy_b]}"
                render_config["scale_load_tag"] = (
                    f"mate::deep_gemm::Mp32ScaleLoadPolicy<{scales.k_tiles}, {operands}>"
                )
            if config.tme_load.k_tiles:
                render_config["tme_load"] = asdict(config.tme_load)
            static_k_tiles = config.tme_load.k_tiles or config.scale_load.k_tiles
            if static_k_tiles:
                render_config["static_problem_k"] = static_k_tiles * config.tile_k
            if config.fixed_problem_k:
                render_config["fixed_problem_k"] = config.fixed_problem_k
                preset = get_mxfp8_preset(
                    config.static_problem_m,
                    config.static_problem_n,
                    config.fixed_problem_k,
                )
                if preset is not None:
                    render_config["static_output_stride"] = preset.static_output_stride
                    render_config["retire_idle_tme_warps"] = (
                        preset.retire_idle_tme_warps
                    )
            del render_config["schedule"]
        render_config.update(
            kernel_header=f"mate/gemm/deep_gemm/{kernel_header}",
            kernel_type=f"mate::deep_gemm::{kernel_type}",
            takes_schedule_and_epilogue_args=config.kind != "fp8_fp4",
            takes_scale_recipe_args=config.kind in ("fp8", "fp4", "mtfp4", "fp8_fp4"),
        )
    return render_config


def _validate_deep_gemm_gemm_kernel_config(config: DeepGemmGemmKernelConfig) -> None:
    partition = config.tile_k_partition
    if config.static_problem_shape is not None and (
        config.static_problem_shape not in MP32_MXFP8_CTA_BY_SHAPE
        or (config.arch, config.kind, config.gemm_type)
        != ("3.2", "fp8", GEMM_TYPE_NORMAL)
        or (config.dtype_a, config.dtype_b, config.dtype_d) != ("e4m3", "e4m3", "bf16")
        or (config.major_a_mode, config.major_b_mode) != ("K", "K")
        or config.epilogue != DEEP_GEMM_EPILOGUE_GEMM
        or (config.scale_recipe_a, config.scale_recipe_b) != ((1, 32), (1, 32))
        or partition.slices != 1
    ):
        raise ValueError(
            "Static problem shapes require a calibrated single-partition MXFP8 GEMM"
        )
    if partition.slices > 1 and (
        (config.arch, config.kind, config.gemm_type) != ("3.2", "fp8", GEMM_TYPE_NORMAL)
        or config.dtype_d != "bf16"
        or config.major_a_mode != "K"
        or config.major_b_mode != "K"
        or config.epilogue != DEEP_GEMM_EPILOGUE_GEMM
        or config.use_tme_epilogue
        or config.lsu_store_elements not in (1, 8)
        or (partition.reducers > 1 and config.lsu_store_elements != 1)
        or config.tme_load.tiles_per_group != 1
    ):
        raise ValueError(
            "Sliced K requires normal K-major MP32 MXFP8, per-squad TME and a direct BF16 store compatible with the reducer count"
        )
    if config.tme_load.k_tiles:
        if (config.arch, config.kind, config.gemm_type) != (
            "3.2",
            "fp8",
            GEMM_TYPE_NORMAL,
        ):
            raise ValueError("Unrolled TME loads require MP32 normal MXFP8 GEMM")
        if config.scale_load.k_tiles not in (0, config.tme_load.k_tiles):
            raise ValueError(
                "TME and scale load policies must agree on the K tile count"
            )
    if config.tme_b_outer_cache_hint not in ("normal", "none"):
        raise ValueError(
            f"Unsupported B TME outer cache hint: {config.tme_b_outer_cache_hint!r}"
        )
    if config.tme_b_outer_cache_hint != "normal" and (
        config.arch != "3.2" or config.kind not in ("fp8", "fp4", "mtfp4")
    ):
        raise ValueError("B TME outer cache hints require MP32 block-scaled GEMM")
    if config.scale_load != Mp32ScaleLoadConfig() and (
        config.arch != "3.2" or config.kind not in ("fp8", "fp4", "mtfp4")
    ):
        raise ValueError("Scale register scheduling requires MP32 block-scaled GEMM")
    if config.static_problem_m < 0 or (
        config.static_problem_m
        and not config.fixed_problem_k
        and config.lsu_store_elements not in (8, 32)
        and partition.slices == 1
    ):
        raise ValueError(
            "Static M must be nonnegative and requires a packed LSU store or sliced K"
        )
    if config.lsu_store_elements not in (1, 8, 32):
        raise ValueError("MP32 LSU stores support 1, 8 or 32 elements per lane")
    if config.lsu_store_elements in (8, 32):
        span = 4 * config.lsu_store_elements
        if config.static_problem_n <= 0 or config.static_problem_n % span:
            store = "PermuteN" if config.lsu_store_elements == 32 else "LsuBf16x8"
            raise ValueError(
                f"{store} requires a positive problem N divisible by {span}, got {config.static_problem_n}"
            )
    if config.lsu_store_elements == 32 and config.dtype_d != "bf16":
        raise ValueError("PermuteN requires BF16 output")
    if config.lsu_store_elements == 32 and (
        config.kind != "fp8"
        or config.major_b_mode != "K"
        or config.scale_recipe_b != (1, 32)
        or config.tile_n % 128
        or config.instruction_n not in (0, 128)
    ):
        raise ValueError(
            "PermuteN requires K-major MXFP8 B, per-row K32 scales and a 128-column SQMMA atom"
        )
    if config.lsu_store_elements in (8, 32) and (
        config.arch != "3.2"
        or config.kind not in ("fp8", "fp4", "mtfp4")
        or config.gemm_type != GEMM_TYPE_NORMAL
        or config.epilogue != DEEP_GEMM_EPILOGUE_GEMM
        or config.use_tme_epilogue
    ):
        raise ValueError(
            "The packed LSU store requires MP32 normal block-scaled GEMM with direct output"
        )
    if config.grid_mode != "persistent":
        if config.grid_mode not in _MP32_TILE_SCHEDULER_TAGS:
            raise ValueError(f"Unsupported CTA grid mode: {config.grid_mode!r}")
        if (config.arch, config.kind, config.gemm_type) != (
            "3.2",
            "fp8",
            GEMM_TYPE_NORMAL,
        ):
            raise ValueError("Calibrated tile schedules require MP32 normal MXFP8 GEMM")
    recipes = (config.scale_recipe_a, config.scale_recipe_b)
    if config.arch == "3.2" and config.kind in ("fp8", "fp4", "mtfp4", "fp8_fp4"):
        if not all(
            len(recipe) == 2
            and recipe[0] > 0
            and recipe[1] > 0
            and (recipe[0] == 1 or recipe[0] % 4 == 0)
            and recipe[1] % 32 == 0
            for recipe in recipes
        ):
            raise ValueError(
                "Unsupported physical scale recipe for MP32 block-scaled GEMM"
            )
        for operand, tile_mn, recipe in (
            ("A", config.tile_m, config.scale_recipe_a),
            ("B", config.tile_n, config.scale_recipe_b),
        ):
            if tile_mn % recipe[0] or config.tile_k % recipe[1]:
                raise ValueError(
                    f"{operand} scale recipe {recipe} must divide kernel tile "
                    f"({tile_mn}, {config.tile_k})"
                )
    elif recipes != ((1, 32), (1, 32)):
        raise ValueError("Physical scale recipes require MP32 block-scaled GEMM")
    schedules = (
        MP32ArchSpec.supported_schedules(config.kind)
        if config.arch == "3.2"
        else ("normal",)
    )
    if config.schedule not in schedules:
        raise ValueError(
            f"Unsupported schedule {config.schedule!r} for {config.kind} GEMM"
        )
    if not isinstance(config.use_tme_epilogue, bool):
        raise TypeError("use_tme_epilogue must be a bool")
    if config.schedule != "normal" or config.use_tme_epilogue:
        if not (
            config.arch == "3.2"
            and config.kind in (*_16BIT_DTYPES, "fp8", "fp4", "mtfp4")
            and config.gemm_type in (GEMM_TYPE_NORMAL, GEMM_TYPE_BATCHED)
        ):
            raise NotImplementedError(
                "TME output and pingpong require normal or batched MP32 SS GEMM"
            )
        if (
            config.use_tme_epilogue
            and config.epilogue != DEEP_GEMM_EPILOGUE_QUANTIZE
            and config.dtype_d not in ("bf16", "fp16", "fp32")
        ):
            raise NotImplementedError("TME output requires BF16, FP16 or FP32")
        if config.schedule == "pingpong" and config.num_mma_warp_squads > 2:
            raise ValueError("Pingpong supports at most two squads per consumer group")
        groups = 2 if config.schedule == "pingpong" else 1
        epilogue_barriers = config.num_mma_warp_squads if config.use_tme_epilogue else 0
        extra_barriers = (4 if groups == 2 else 0) + groups * epilogue_barriers
        if not 2 <= config.stages <= (63 - extra_barriers) // 2:
            raise ValueError(
                "Pipeline, pingpong and epilogue exceed the MP32 barrier budget"
            )
    if config.instruction_m or config.instruction_n:
        if not (
            config.arch == "3.2"
            and config.kind == "fp8"
            and config.gemm_type in (GEMM_TYPE_NORMAL, GEMM_TYPE_BATCHED)
            and config.major_a_mode == config.major_b_mode == "K"
        ):
            raise NotImplementedError(
                "Explicit MMA shapes require normal or batched MP32 GEMM with K-major MXFP8 operands"
            )
        for extent, tile in (
            (config.instruction_m, config.tile_m),
            (config.instruction_n, config.tile_n),
        ):
            if extent != 0 and (extent not in (32, 64, 128) or tile % extent):
                raise ValueError("MMA M/N must divide the tile and be 32, 64 or 128")
        if config.tile_k not in (32, 64, 128, 256):
            raise ValueError("Explicit MMA TileK is unsupported for the input dtype")
    if config.arch == "3.2":
        if config.gemm_type not in (
            GEMM_TYPE_NORMAL,
            GEMM_TYPE_BATCHED,
            GEMM_TYPE_M_GROUPED_CONTIGUOUS,
            GEMM_TYPE_M_GROUPED_MASKED,
        ):
            raise NotImplementedError(
                "MP32 supports normal, batched, M-grouped contiguous and M-grouped masked GEMM"
            )
        if config.epilogue not in (
            DEEP_GEMM_EPILOGUE_GEMM,
            DEEP_GEMM_EPILOGUE_QUANTIZE,
        ):
            raise NotImplementedError("MP32 supports GEMM and quantize epilogues")
        supports_mn_major_inputs = (
            config.kind in (*_16BIT_DTYPES, "fp8")
            and config.gemm_type == GEMM_TYPE_NORMAL
        )
        if config.major_a_mode == "M" and not supports_mn_major_inputs:
            raise ValueError("MP32 M-major A requires normal FP16, BF16 or MXFP8 GEMM")
        if config.major_b_mode == "N" and not supports_mn_major_inputs:
            raise ValueError("MP32 N-major B requires normal FP16, BF16 or MXFP8 GEMM")
        if config.kind in ("fp8", "fp4", "mtfp4") and (
            config.quant_tile != 32
            or config.scale_accumulation_mode != FP8_SCALE_ACCUMULATION_MODE_ITERATIVE
        ):
            raise ValueError(
                "MP32 MXFP uses native K32 scales without software accumulation modes"
            )
    elif config.arch == "3.1":
        if config.kind not in ("bf16", "fp8"):
            raise NotImplementedError("MP31 DeepGEMM JIT supports BF16 and FP8 only")
        if config.dtype_d != "bf16":
            raise NotImplementedError("MP31 DeepGEMM JIT requires BF16 output")
        if config.major_a_mode == "M":
            raise ValueError("MP31 DeepGEMM JIT requires K-major A")
        if config.major_b_mode == "N" and not (
            config.kind == "fp8" and config.gemm_type == GEMM_TYPE_M_GROUPED_CONTIGUOUS
        ):
            raise ValueError("MP31 N-major B requires FP8 M-grouped contiguous GEMM")
        if config.kind == "fp8" and (config.dtype_a, config.dtype_b) != (
            "e4m3",
            "e4m3",
        ):
            raise NotImplementedError("MP31 JIT currently supports E4M3 x E4M3 only")
    else:
        raise ValueError(f"Unsupported DeepGEMM architecture: {config.arch}")

    if config.kind not in _SUPPORTED_KINDS:
        raise ValueError(
            f"Unsupported DeepGEMM GEMM kind: {config.kind}. "
            f"Expected one of {_SUPPORTED_KINDS}"
        )
    if config.gemm_type not in _SUPPORTED_GEMM_TYPES:
        raise ValueError(
            f"Unsupported DeepGEMM GEMM type: {config.gemm_type}. "
            f"Expected one of {_SUPPORTED_GEMM_TYPES}"
        )
    if (
        config.gemm_type == GEMM_TYPE_BATCHED
        and config.arch == "3.2"
        and config.kind not in (*_16BIT_DTYPES, "fp8", "fp4", "mtfp4")
    ):
        raise NotImplementedError("MP32 batched kernels currently require SS GEMM")
    if config.epilogue == DEEP_GEMM_EPILOGUE_QUANTIZE:
        if config.kind not in (*_16BIT_DTYPES, "fp8", "fp4", "mtfp4"):
            raise NotImplementedError(
                "Output quantization currently supports SS GEMM only"
            )
        if config.arch != "3.2" or config.dtype_d not in _QUANT_OUTPUT_DTYPES:
            raise ValueError(
                "Output quantization requires MP32 and E2M1/E4M3/E5M2 output"
            )
        if config.output_scale_format not in _QUANT_SCALE_ELEMENT_TYPES:
            raise ValueError("output_scale_format must be ue8m0 or ue4m3")
        if config.tile_n % 32:
            raise ValueError("TileN must contain complete N32 groups")
    elif config.dtype_d not in _OUTPUT_DTYPES:
        raise ValueError("Output dtype must be fp16, bf16 or fp32")
    if config.major_a_mode not in ("K", "M"):
        raise ValueError(f"Unsupported DeepGEMM A major mode: {config.major_a_mode}")
    if config.major_b_mode not in _SUPPORTED_MAJOR_B_MODES:
        raise ValueError(
            f"Unsupported DeepGEMM B major mode: {config.major_b_mode}. "
            f"Expected one of {_SUPPORTED_MAJOR_B_MODES}"
        )
    if config.kind == "fp8":
        if config.dtype_a not in _FP8_DTYPES or config.dtype_b not in _FP8_DTYPES:
            raise ValueError("FP8 operands must be E4M3 or E5M2")
        if config.scale_accumulation_mode not in _FP8_SCALE_ACCUMULATION_MODES:
            raise ValueError(
                "Unsupported DeepGEMM FP8 scale accumulation mode: "
                f"{config.scale_accumulation_mode}. "
                f"Expected one of {_FP8_SCALE_ACCUMULATION_MODES}"
            )
    elif config.kind in ("fp4", "mtfp4"):
        if (config.dtype_a, config.dtype_b) != ("e2m1", "e2m1"):
            raise ValueError("FP4 operands must both be E2M1")
    elif config.kind == "fp8_fp4":
        if not (
            (config.dtype_a == "e2m1" and config.dtype_b in _FP8_DTYPES)
            or (config.dtype_a in _FP8_DTYPES and config.dtype_b == "e2m1")
        ):
            raise ValueError("Mixed-input GEMM requires FP8 x FP4 or FP4 x FP8")
    if config.epilogue not in _DEEP_GEMM_EPILOGUES:
        raise ValueError(
            f"Unsupported DeepGEMM epilogue: {config.epilogue}. "
            f"Expected one of {_DEEP_GEMM_EPILOGUES}"
        )
    if config.epilogue == DEEP_GEMM_EPILOGUE_HEAD_SPLITS:
        if config.kind != "fp8" or config.gemm_type != GEMM_TYPE_NORMAL:
            raise ValueError(
                "Head-splits epilogue is only supported for normal FP8 GEMM"
            )
        left, mid, right = config.head_splits
        if left <= 0 or mid < 0 or right <= 0:
            raise ValueError(f"Invalid head_splits: {config.head_splits}")

    if (
        config.arch == "3.2"
        and config.kind in (*_16BIT_DTYPES, "fp8")
        and config.gemm_type == GEMM_TYPE_NORMAL
        and config.major_a_mode == config.major_b_mode == "K"
        and config.epilogue != DEEP_GEMM_EPILOGUE_QUANTIZE
    ):
        # Validate ordinary plans with the selector model; quantized storage is checked by the kernel.
        desc = GemmDesc(
            config.arch,
            config.kind,
            config.gemm_type,
            config.tile_m,
            config.tile_n,
            config.tile_k,
            config.dtype_a,
            config.dtype_b,
            config.dtype_d,
            "K",
            "K",
        )
        layout = Layout(
            config.tile_m,
            config.tile_n,
            config.tile_k,
            instruction_m=config.instruction_m or None,
            instruction_n=config.instruction_n or None,
            schedule="pingpong" if config.schedule == "pingpong" else "normal",
            use_tme_epilogue=config.use_tme_epilogue,
            lsu_store_elements=config.lsu_store_elements,
            tile_k_partition=partition,
        )
        error = MP32ArchSpec.get_layout_error(desc, layout)
        if error is not None:
            raise ValueError(error)
        atom_m, atom_n, _ = layout.mp32_instruction_shape()
        if (atom_m * atom_n // 128) % partition.reducers:
            raise ValueError(
                "The reducer count must divide the per-lane output fragment"
            )
        launch = MP32ArchSpec.get_launch_config(desc, layout)
        if config.num_mma_warp_squads != launch.num_mma_warp_squads:
            raise ValueError("num_mma_warp_squads must match the MMA tile partition")
        storage = MP32ArchSpec.get_storage_config(desc, layout)
        if (
            MP32ArchSpec.get_pipeline_config(
                desc, layout, storage, stages=config.stages
            )
            is None
        ):
            raise ValueError("Pipeline exceeds MP32 shared memory or barrier budget")


def _normalize_fp8_scale_accumulation_mode(mode: object, *, allow_auto: bool) -> str:
    key = str(mode).strip().lower()
    normalized = _FP8_SCALE_ACCUMULATION_MODE_ALIASES.get(key)
    allowed = (
        (FP8_SCALE_ACCUMULATION_MODE_AUTO, *_FP8_SCALE_ACCUMULATION_MODES)
        if allow_auto
        else _FP8_SCALE_ACCUMULATION_MODES
    )
    if normalized not in allowed:
        raise ValueError(
            f"Unsupported DeepGEMM FP8 scale accumulation mode: {mode}. "
            f"Expected one of {allowed}"
        )
    return normalized


def _resolve_fp8_scale_accumulation_mode(
    tile_m: int, override: Optional[str] = None
) -> str:
    mode = override
    if mode is None:
        mode = os.environ.get(
            _FP8_SCALE_ACCUMULATION_MODE_ENV, FP8_SCALE_ACCUMULATION_MODE_AUTO
        )
    normalized = _normalize_fp8_scale_accumulation_mode(mode, allow_auto=True)
    if normalized == FP8_SCALE_ACCUMULATION_MODE_AUTO:
        return (
            FP8_SCALE_ACCUMULATION_MODE_DUAL_BUFFER
            if tile_m <= 64
            else FP8_SCALE_ACCUMULATION_MODE_ITERATIVE
        )
    return normalized


def _normalize_deep_gemm_gemm_config(
    config: Mapping[str, Any] | DeepGemmGemmKernelConfig,
) -> DeepGemmGemmKernelConfig:
    if isinstance(config, DeepGemmGemmKernelConfig):
        return config

    kind = str(config["kind"])
    arch = str(config["arch"])
    default_dtype = "e2m1" if kind in ("fp4", "mtfp4") else "e4m3"
    dtype_a = str(config.get("dtype_a", default_dtype))
    dtype_b = str(config.get("dtype_b", default_dtype))
    default_quant_tile = (
        0 if kind in (*_16BIT_DTYPES, "fp8_fp4") else (32 if arch == "3.2" else 128)
    )
    scale_accumulation_mode = FP8_SCALE_ACCUMULATION_MODE_ITERATIVE
    if kind in ("fp8", "fp4", "mtfp4"):
        scale_accumulation_mode = _normalize_fp8_scale_accumulation_mode(
            config.get(
                "scale_accumulation_mode", FP8_SCALE_ACCUMULATION_MODE_ITERATIVE
            ),
            allow_auto=False,
        )
    head_splits_config = tuple(
        int(split) for split in config.get("head_splits", (0, 0, 0))
    )
    if len(head_splits_config) != 3:
        raise ValueError(f"head_splits must have 3 elements, got {head_splits_config}")
    head_splits = (
        head_splits_config[0],
        head_splits_config[1],
        head_splits_config[2],
    )
    tile_k = int(config["tile_k"])
    legacy_instruction_k = int(config.get("instruction_k", 0))
    if legacy_instruction_k not in (0, tile_k):
        raise ValueError(
            "instruction_k is derived from tile_k for the current mainloop"
        )
    scale_load = config.get("scale_load", {})
    if not isinstance(scale_load, Mp32ScaleLoadConfig):
        scale_load = Mp32ScaleLoadConfig(
            policy=scale_load.get("policy", "double_buffered"),
            k_tiles=scale_load.get("k_tiles", 0),
            policy_b=scale_load.get("policy_b"),
        )
    tme_load = config.get("tme_load", {})
    if not isinstance(tme_load, Mp32TmeLoadConfig):
        tme_load = Mp32TmeLoadConfig(**tme_load)
    partition = config.get("tile_k_partition", {})
    instruction_m = int(config.get("instruction_m", 0))
    instruction_n = int(config.get("instruction_n", 0))
    if "atom_layout_mnk" in config:
        squads_m, squads_n, num_k_slices = config["atom_layout_mnk"]
        tile_m, tile_n = int(config["tile_m"]), int(config["tile_n"])
        if (
            any(
                type(squad_count) is not int or squad_count <= 0
                for squad_count in (squads_m, squads_n, num_k_slices)
            )
            or tile_m % squads_m
            or tile_n % squads_n
        ):
            raise ValueError("AtomLayoutMNK must cover the operand tile exactly")
        layout_instruction_m, layout_instruction_n = (
            tile_m // squads_m,
            tile_n // squads_n,
        )
        if instruction_m not in (0, layout_instruction_m) or instruction_n not in (
            0,
            layout_instruction_n,
        ):
            raise ValueError("AtomLayoutMNK and the instruction shape disagree")
        default_instruction_m, default_instruction_n, _ = Layout(
            tile_m, tile_n, tile_k
        ).mp32_instruction_shape()
        instruction_m = instruction_m or (
            layout_instruction_m if layout_instruction_m != default_instruction_m else 0
        )
        instruction_n = instruction_n or (
            layout_instruction_n if layout_instruction_n != default_instruction_n else 0
        )
        partition = Mp32TileKPartition(num_k_slices, config.get("reducers", 1))
    if not isinstance(partition, Mp32TileKPartition):
        partition = Mp32TileKPartition(**partition)
    legacy_raster_order = str(config.get("raster_order", "along_n"))
    if legacy_raster_order != "along_n":
        raise NotImplementedError("MP32 GEMM requires along_n raster order")
    return DeepGemmGemmKernelConfig(
        kind=kind,
        gemm_type=str(config["gemm_type"]),
        tile_m=int(config["tile_m"]),
        tile_n=int(config["tile_n"]),
        tile_k=tile_k,
        stages=int(config["stages"]),
        num_mma_warp_squads=int(config["num_mma_warp_squads"]),
        quant_tile=int(config.get("quant_tile", default_quant_tile)),
        scale_accumulation_mode=scale_accumulation_mode,
        epilogue=str(config.get("epilogue", DEEP_GEMM_EPILOGUE_GEMM)),
        head_splits=head_splits,
        major_b_mode=str(config.get("major_b_mode", "K")).upper(),
        major_a_mode=str(config.get("major_a_mode", "K")).upper(),
        arch=arch,
        dtype_a=dtype_a,
        dtype_b=dtype_b,
        dtype_d=str(config.get("dtype_d", "bf16")),
        instruction_m=instruction_m,
        instruction_n=instruction_n,
        schedule=str(config.get("schedule", "normal")),
        use_tme_epilogue=config.get("use_tme_epilogue", False),
        output_scale_format=str(config.get("output_scale_format", "ue8m0")),
        scale_recipe_a=tuple(config.get("scale_recipe_a", (1, 32))),
        scale_recipe_b=tuple(config.get("scale_recipe_b", (1, 32))),
        grid_mode=str(config.get("grid_mode", "persistent")),
        lsu_store_elements=int(config.get("lsu_store_elements", 1)),
        static_problem_n=int(config.get("static_problem_n", 0)),
        static_problem_m=int(config.get("static_problem_m", 0)),
        scale_load=scale_load,
        tme_load=tme_load,
        tile_k_partition=partition,
        fixed_problem_k=int(config.get("fixed_problem_k", 0)),
        tme_b_outer_cache_hint=str(config.get("tme_b_outer_cache_hint", "normal")),
    )


def _render_deep_gemm_gemm_source(
    config: Mapping[str, Any] | DeepGemmGemmKernelConfig,
) -> str:
    kernel_config = _normalize_deep_gemm_gemm_config(config)
    render_config = _deep_gemm_gemm_config_dict(kernel_config)
    render_config["func_name"] = deep_gemm_gemm_dispatch_name(kernel_config)
    if kernel_config.arch == "3.2":
        template = get_deep_gemm_gemm_template("mp32_gemm_kern.j2")
    elif kernel_config.kind == "bf16":
        template = get_deep_gemm_gemm_template("bf16_gemm_kern.j2")
    else:
        template = get_deep_gemm_gemm_template("fp8_gemm_1d2d_kern.j2")
    return (
        TVM_HEADER + template.render(render_config) + EXPORT_FUNC.render(render_config)
    )


def _freeze_deep_gemm_gemm_config(
    config: DeepGemmGemmKernelConfig,
) -> tuple[
    str,
    str,
    int,
    int,
    int,
    int,
    int,
    int,
    str,
    str,
    tuple[int, int, int],
    str,
    str,
    str,
    str,
    str,
    str,
    str,
    bool,
    str,
    tuple[int, int],
    tuple[int, int],
    str,
    int,
    int,
    Mp32ScaleLoadConfig,
    str,
    int,
    Mp32TmeLoadConfig,
    Mp32TileKPartition,
    int,
    int,
    int,
]:
    return (
        config.kind,
        config.gemm_type,
        config.tile_m,
        config.tile_n,
        config.tile_k,
        config.stages,
        config.num_mma_warp_squads,
        config.quant_tile,
        config.scale_accumulation_mode,
        config.epilogue,
        config.head_splits,
        config.major_b_mode,
        config.arch,
        config.dtype_a,
        config.dtype_b,
        config.dtype_d,
        config.major_a_mode,
        config.schedule,
        config.use_tme_epilogue,
        config.output_scale_format,
        config.scale_recipe_a,
        config.scale_recipe_b,
        config.grid_mode,
        config.lsu_store_elements,
        config.static_problem_n,
        config.scale_load,
        config.tme_b_outer_cache_hint,
        config.static_problem_m,
        config.tme_load,
        config.tile_k_partition,
        config.fixed_problem_k,
        config.instruction_m,
        config.instruction_n,
    )


@functools.cache
def _load_deep_gemm_gemm_module(
    frozen_config: tuple[
        str,
        str,
        int,
        int,
        int,
        int,
        int,
        int,
        str,
        str,
        tuple[int, int, int],
        str,
        str,
        str,
        str,
        str,
        str,
        str,
        bool,
        str,
        tuple[int, int],
        tuple[int, int],
        str,
        int,
        int,
        Mp32ScaleLoadConfig,
        str,
        int,
        Mp32TmeLoadConfig,
        Mp32TileKPartition,
        int,
        int,
        int,
    ],
):
    config = DeepGemmGemmKernelConfig(*frozen_config)
    return gen_deep_gemm_gemm_spec(config).build_and_load()


def get_deep_gemm_gemm_module(
    kind: str,
    gemm_type: str,
    config_m: int | None = None,
    alignment_m: int = 128,
    config: Optional[GemmJitConfig] = None,
    scale_accumulation_mode: Optional[str] = None,
    epilogue: str = DEEP_GEMM_EPILOGUE_GEMM,
    head_splits: tuple[int, int, int] = (0, 0, 0),
    major_b_mode: str = "K",
    config_n: int | None = None,
    config_k: int | None = None,
    arch: str = "3.1",
    dtype_a: str = "e4m3",
    dtype_b: str = "e4m3",
    output_dtype: Optional[torch.dtype] = None,
    major_a_mode: str = "K",
    output_scale_format: str = "ue8m0",
    scale_recipe_a: tuple[int, int] = (1, 32),
    scale_recipe_b: tuple[int, int] = (1, 32),
):
    dtype_d = "bf16"
    if arch == "3.2" and output_dtype is not None:
        dtype_d = (
            {v[0]: k for k, v in _QUANT_OUTPUT_DTYPES.items()}[output_dtype]
            if epilogue == DEEP_GEMM_EPILOGUE_QUANTIZE
            else _OUTPUT_DTYPE_NAMES[output_dtype]
        )
    kernel_config = _resolve_deep_gemm_gemm_kernel_config(
        kind=kind,
        gemm_type=gemm_type,
        config_m=config_m,
        config_n=config_n,
        config_k=config_k,
        alignment_m=alignment_m,
        config=config,
        scale_accumulation_mode=scale_accumulation_mode,
        epilogue=epilogue,
        output_scale_format=output_scale_format,
        head_splits=head_splits,
        major_b_mode=major_b_mode,
        arch=arch,
        dtype_a=dtype_a,
        dtype_b=dtype_b,
        dtype_d=dtype_d,
        major_a_mode=major_a_mode.upper(),
        scale_recipe_a=scale_recipe_a,
        scale_recipe_b=scale_recipe_b,
    )
    return (
        deep_gemm_gemm_dispatch_name(kernel_config),
        _load_deep_gemm_gemm_module(_freeze_deep_gemm_gemm_config(kernel_config)),
    )


def _make_kernel_config(
    *,
    kind: str,
    gemm_type: str,
    config: GemmJitConfig,
    static_problem_n: int = 0,
    static_problem_m: int = 0,
    fixed_problem_k: int = 0,
    scale_accumulation_mode: Optional[str] = None,
    epilogue: str = DEEP_GEMM_EPILOGUE_GEMM,
    head_splits: tuple[int, int, int] = (0, 0, 0),
    major_b_mode: str = "K",
    arch: str = "3.1",
    dtype_a: str = "e4m3",
    dtype_b: str = "e4m3",
    dtype_d: str = "bf16",
    major_a_mode: str = "K",
    output_scale_format: str = "ue8m0",
    scale_recipe_a: tuple[int, int] = (1, 32),
    scale_recipe_b: tuple[int, int] = (1, 32),
) -> DeepGemmGemmKernelConfig:
    tile_k = config.tile_k if config.tile_k is not None else 128
    quant_tile = 0
    resolved_scale_mode = FP8_SCALE_ACCUMULATION_MODE_ITERATIVE

    if kind in _16BIT_DTYPES:
        tile_k = config.tile_k if config.tile_k is not None else 64
    elif kind in ("fp8", "fp4", "mtfp4"):
        quant_tile = 32 if arch == "3.2" else 128
        if arch == "3.2":
            if scale_accumulation_mode not in (
                None,
                FP8_SCALE_ACCUMULATION_MODE_AUTO,
                FP8_SCALE_ACCUMULATION_MODE_ITERATIVE,
            ):
                raise ValueError(
                    "MP32 MXFP does not use software scale accumulation modes"
                )
        else:
            resolved_scale_mode = _resolve_fp8_scale_accumulation_mode(
                config.tile_m,
                scale_accumulation_mode
                if scale_accumulation_mode is not None
                else config.scale_accumulation_mode,
            )

    return DeepGemmGemmKernelConfig(
        kind=kind,
        gemm_type=gemm_type,
        tile_m=config.tile_m,
        tile_n=config.tile_n,
        tile_k=tile_k,
        stages=config.stages,
        num_mma_warp_squads=config.num_mma_warp_squads,
        quant_tile=quant_tile,
        scale_accumulation_mode=resolved_scale_mode,
        scale_recipe_a=scale_recipe_a,
        scale_recipe_b=scale_recipe_b,
        epilogue=epilogue,
        output_scale_format=output_scale_format,
        head_splits=head_splits,
        major_b_mode=major_b_mode,
        major_a_mode=major_a_mode,
        instruction_m=config.instruction_m or 0,
        instruction_n=config.instruction_n or 0,
        schedule=config.schedule,
        use_tme_epilogue=config.use_tme_epilogue,
        grid_mode=config.grid_mode,
        lsu_store_elements=config.lsu_store_elements,
        static_problem_n=static_problem_n,
        static_problem_m=static_problem_m,
        fixed_problem_k=fixed_problem_k,
        scale_load=config.scale_load,
        tme_load=config.tme_load,
        tile_k_partition=config.tile_k_partition,
        tme_b_outer_cache_hint=config.tme_b_outer_cache_hint,
        arch=arch,
        dtype_a=dtype_a,
        dtype_b=dtype_b,
        dtype_d=dtype_d,
    )


def _resolve_deep_gemm_gemm_kernel_config(
    *,
    kind: str,
    gemm_type: str,
    config_m: int | None,
    config_n: int | None = None,
    config_k: int | None = None,
    alignment_m: int = 128,
    config: Optional[GemmJitConfig] = None,
    scale_accumulation_mode: Optional[str] = None,
    epilogue: str = DEEP_GEMM_EPILOGUE_GEMM,
    head_splits: tuple[int, int, int] = (0, 0, 0),
    major_b_mode: str = "K",
    arch: str = "3.1",
    dtype_a: str = "e4m3",
    dtype_b: str = "e4m3",
    dtype_d: str = "bf16",
    major_a_mode: str = "K",
    output_scale_format: str = "ue8m0",
    scale_recipe_a: tuple[int, int] = (1, 32),
    scale_recipe_b: tuple[int, int] = (1, 32),
) -> DeepGemmGemmKernelConfig:
    static_shape = None
    registered_shape = (
        epilogue == DEEP_GEMM_EPILOGUE_GEMM
        and (config_m, config_n, config_k) in MP32_MXFP8_CTA_BY_SHAPE
    )
    if config is None or (
        registered_shape and config.num_ctas and config.tile_k_partition.slices == 1
    ):
        if config_m is not None and config_n is not None and config_k is not None:
            desc = GemmDesc(
                arch=arch,
                kind=kind,
                gemm_type=gemm_type,
                m=config_m,
                n=config_n,
                k=config_k,
                dtype_a=kind if kind in ("bf16", "fp16") else dtype_a,
                dtype_b=kind if kind in ("bf16", "fp16") else dtype_b,
                dtype_d=dtype_d,
                major_a_mode=major_a_mode.upper(),
                major_b_mode=major_b_mode.upper(),
                scale_recipe_a=scale_recipe_a,
                scale_recipe_b=scale_recipe_b,
            )
            preset = select_gemm_config(desc, alignment_m=alignment_m)
            if config is None:
                config = preset
            # Explicit overrides and sliced-K kernels keep their original shape contract.
            if (
                registered_shape
                and preset.num_ctas
                and preset.tile_k_partition.slices == 1
                and config == preset
            ):
                static_shape = (config_m, config_n, config_k)
        else:
            config = legacy.select_deep_gemm_gemm_config(
                kind=kind,
                gemm_type=gemm_type,
                config_m=config_m,
                config_n=config_n,
                alignment_m=alignment_m,
                arch=arch,
                dtype_a=dtype_a,
            )
    packed_store = config.lsu_store_elements in (8, 32)
    specialize_m = (
        (packed_store or config.tile_k_partition.slices > 1)
        and config.grid_mode not in ("persistent", "direct_n")
        and (config_m, config_n, config_k) in MP32_MXFP8_CTA_BY_SHAPE
    )
    if static_shape is None:
        static_m = (config_m or 0) if specialize_m else 0
        static_n = (
            (config_n or 0) if packed_store or config.tile_k_partition.slices > 1 else 0
        )
        static_k = 0
    else:
        static_m, static_n, static_k = static_shape
    kernel_config = _make_kernel_config(
        kind=kind,
        gemm_type=gemm_type,
        config=config,
        static_problem_m=static_m,
        static_problem_n=static_n,
        fixed_problem_k=static_k,
        scale_accumulation_mode=scale_accumulation_mode,
        epilogue=epilogue,
        output_scale_format=output_scale_format,
        head_splits=head_splits,
        major_b_mode=major_b_mode.upper(),
        dtype_a=dtype_a,
        dtype_b=dtype_b,
        arch=arch,
        dtype_d=dtype_d,
        major_a_mode=major_a_mode.upper(),
        scale_recipe_a=scale_recipe_a,
        scale_recipe_b=scale_recipe_b,
    )
    static_k_tiles = kernel_config.tme_load.k_tiles or kernel_config.scale_load.k_tiles
    if config_k is not None and static_k_tiles:
        expected_k = static_k_tiles * kernel_config.tile_k
        if config_k != expected_k:
            policy = "TME" if kernel_config.tme_load.k_tiles else "Scale"
            raise ValueError(
                f"{policy} load policy requires K={expected_k}, got {config_k}"
            )
    return kernel_config


def get_deep_gemm_gemm_aot_configs() -> list[dict[str, object]]:
    architectures = jit_env.resolve_musa_arch_list()
    configs: list[DeepGemmGemmKernelConfig] = []

    gemm_types = (
        GEMM_TYPE_NORMAL,
        GEMM_TYPE_M_GROUPED_CONTIGUOUS,
        GEMM_TYPE_M_GROUPED_CONTIGUOUS_PSUM,
        GEMM_TYPE_M_GROUPED_MASKED,
        GEMM_TYPE_BATCHED,
    )
    if "mp31" in architectures:
        for gemm_type in gemm_types:
            for jit_config in legacy.DEEP_GEMM_CONFIGS:
                configs.append(
                    _make_kernel_config(
                        kind="bf16", gemm_type=gemm_type, config=jit_config
                    )
                )
                configs.append(
                    _make_kernel_config(
                        kind="fp8", gemm_type=gemm_type, config=jit_config
                    )
                )
                if gemm_type == GEMM_TYPE_M_GROUPED_CONTIGUOUS:
                    configs.append(
                        _make_kernel_config(
                            kind="fp8",
                            gemm_type=gemm_type,
                            config=jit_config,
                            major_b_mode="N",
                        )
                    )

    if "mp32" in architectures:
        mp32_gemm_types = (
            GEMM_TYPE_NORMAL,
            GEMM_TYPE_M_GROUPED_CONTIGUOUS,
            GEMM_TYPE_M_GROUPED_MASKED,
        )
        for gemm_type in mp32_gemm_types:
            for jit_config in legacy.DEEP_GEMM_MP32_16BIT_CONFIGS:
                for kind in ("bf16", "fp16"):
                    configs.append(
                        _make_kernel_config(
                            kind=kind,
                            gemm_type=gemm_type,
                            config=jit_config,
                            arch="3.2",
                        )
                    )
            for jit_config in legacy.DEEP_GEMM_MP32_FP8_CONFIGS:
                for dtype_a in ("e4m3", "e5m2"):
                    for dtype_b in ("e4m3", "e5m2"):
                        configs.append(
                            _make_kernel_config(
                                kind="fp8",
                                gemm_type=gemm_type,
                                config=jit_config,
                                arch="3.2",
                                dtype_a=dtype_a,
                                dtype_b=dtype_b,
                            )
                        )
            for jit_config in legacy.DEEP_GEMM_MP32_FP4_CONFIGS:
                for kind in ("fp4", "mtfp4"):
                    configs.append(
                        _make_kernel_config(
                            kind=kind,
                            gemm_type=gemm_type,
                            config=jit_config,
                            arch="3.2",
                            dtype_a="e2m1",
                            dtype_b="e2m1",
                        )
                    )
            for jit_config in legacy.DEEP_GEMM_FP8_FP4_CONFIGS.values():
                for dtype_a, dtype_b in (
                    ("e4m3", "e2m1"),
                    ("e5m2", "e2m1"),
                    ("e2m1", "e4m3"),
                    ("e2m1", "e5m2"),
                ):
                    configs.append(
                        _make_kernel_config(
                            kind="fp8_fp4",
                            gemm_type=gemm_type,
                            config=legacy.select_deep_gemm_gemm_config(
                                kind="fp8_fp4",
                                gemm_type=gemm_type,
                                config_m=jit_config.tile_m,
                                config_n=jit_config.tile_n,
                                alignment_m=jit_config.tile_m,
                                dtype_a=dtype_a,
                                arch="3.2",
                            ),
                            arch="3.2",
                            dtype_a=dtype_a,
                            dtype_b=dtype_b,
                        )
                    )

    for config in tuple(configs):
        if (
            config.arch == "3.2"
            and config.kind in (*_16BIT_DTYPES, "fp8")
            and config.gemm_type == GEMM_TYPE_NORMAL
        ):
            for major_a, major_b in (("K", "N"), ("M", "N"), ("M", "K")):
                configs.append(
                    replace(config, major_a_mode=major_a, major_b_mode=major_b)
                )
    for config in tuple(configs):
        if config.arch != "3.2":
            continue
        for dtype_d in _OUTPUT_DTYPES:
            if dtype_d == config.dtype_d:
                continue
            configs.append(replace(config, dtype_d=dtype_d))
    if "mp32" in architectures:
        for m, n, k in MP32_MXFP8_CTA_BY_SHAPE:
            config = _resolve_deep_gemm_gemm_kernel_config(
                kind="fp8",
                gemm_type=GEMM_TYPE_NORMAL,
                arch="3.2",
                config_m=m,
                config_n=n,
                config_k=k,
            )
            configs.append(config)
            if config.grid_mode != "persistent":
                # The default policy can use this same tile with a persistent grid.
                if config.tile_k_partition.slices > 1:
                    config = replace(
                        config,
                        tile_k_partition=Mp32TileKPartition(),
                        num_mma_warp_squads=config.num_mma_warp_squads
                        // config.tile_k_partition.slices,
                        scale_load=Mp32ScaleLoadConfig(),
                        lsu_store_elements=1,
                        static_problem_n=0,
                    )
                configs.append(
                    replace(
                        config,
                        grid_mode="persistent",
                        fixed_problem_k=0,
                        static_problem_n=config.static_problem_n
                        if config.lsu_store_elements in (8, 32)
                        else 0,
                        tme_b_outer_cache_hint="normal",
                        static_problem_m=0,
                        tme_load=Mp32TmeLoadConfig(),
                    )
                )
    deduped = {}
    for kernel_config in configs:
        deduped[deep_gemm_gemm_dispatch_name(kernel_config)] = kernel_config
    return [
        _deep_gemm_gemm_config_dict(kernel_config) for kernel_config in deduped.values()
    ]


def gen_deep_gemm_gemm_spec(
    config: Mapping[str, Any] | DeepGemmGemmKernelConfig,
) -> JitSpec:
    kernel_config = _normalize_deep_gemm_gemm_config(config)
    dispatch_name = deep_gemm_gemm_dispatch_name(kernel_config)
    arch = Arch.parse(kernel_config.arch)
    source_file = _generated_source_path(dispatch_name, arch)
    cuda_flags = (
        DEEP_GEMM_FP8_FP4_EXTRA_CUDA_CFLAGS
        if kernel_config.kind == "fp8_fp4"
        else DEEP_GEMM_GEMM_EXTRA_CUDA_CFLAGS
    )
    return gen_jit_spec(
        name=dispatch_name,
        sources=[source_file],
        generated_sources={source_file: _render_deep_gemm_gemm_source(kernel_config)},
        extra_cflags=list(DEEP_GEMM_GEMM_EXTRA_CFLAGS),
        extra_cuda_cflags=list(cuda_flags),
        target_arch=arch,
        extra_ldflags=list(get_mudnn_ldflags()),
        extra_include_paths=deep_gemm_gemm_extra_include_paths(),
    )


def gen_deep_gemm_gemm_specs(
    configs: Sequence[Mapping[str, object] | DeepGemmGemmKernelConfig],
) -> list[JitSpec]:
    return [gen_deep_gemm_gemm_spec(config) for config in configs]


def gen_deep_gemm_gemm_aot() -> list[JitSpec]:
    return gen_deep_gemm_gemm_specs(get_deep_gemm_gemm_aot_configs())


__all__ = [
    "GemmJitConfig",
    "DeepGemmGemmKernelConfig",
    "GEMM_TYPE_NORMAL",
    "GEMM_TYPE_BATCHED",
    "GEMM_TYPE_M_GROUPED_CONTIGUOUS",
    "GEMM_TYPE_M_GROUPED_CONTIGUOUS_PSUM",
    "GEMM_TYPE_M_GROUPED_MASKED",
    "DEEP_GEMM_EPILOGUE_GEMM",
    "DEEP_GEMM_EPILOGUE_HEAD_SPLITS",
    "FP8_SCALE_ACCUMULATION_MODE_AUTO",
    "FP8_SCALE_ACCUMULATION_MODE_ITERATIVE",
    "FP8_SCALE_ACCUMULATION_MODE_DUAL_BUFFER",
    "get_deep_gemm_gemm_aot_configs",
    "get_deep_gemm_gemm_module",
    "gen_deep_gemm_gemm_spec",
    "gen_deep_gemm_gemm_specs",
    "gen_deep_gemm_gemm_aot",
]
