"""Existing table-backed selection and default configuration tables."""

from dataclasses import replace
from typing import Optional

from mate.jit.gemm.deep_gemm.heuristics.config import (
    GEMM_TYPE_NORMAL,
    GEMM_TYPE_M_GROUPED_CONTIGUOUS,
    GEMM_TYPE_M_GROUPED_CONTIGUOUS_PSUM,
    GEMM_TYPE_M_GROUPED_MASKED,
    GemmJitConfig,
)

DEEP_GEMM_CONFIGS = [
    GemmJitConfig(tile_m=32, tile_n=256, stages=4, num_mma_warp_squads=2),
    GemmJitConfig(tile_m=64, tile_n=256, stages=3, num_mma_warp_squads=2),
    GemmJitConfig(tile_m=128, tile_n=256, stages=3, num_mma_warp_squads=2),
    GemmJitConfig(tile_m=256, tile_n=256, stages=3, num_mma_warp_squads=4),
]


DEEP_GEMM_MP32_CONFIGS = [
    GemmJitConfig(tile_m=128, tile_n=128, stages=4, num_mma_warp_squads=1),
    GemmJitConfig(tile_m=128, tile_n=256, stages=4, num_mma_warp_squads=2),
]

DEEP_GEMM_MP32_16BIT_CONFIGS = [
    *DEEP_GEMM_MP32_CONFIGS,
    GemmJitConfig(tile_m=256, tile_n=256, stages=3, num_mma_warp_squads=4),
]

DEEP_GEMM_MP32_BF16_CONFIGS = DEEP_GEMM_MP32_16BIT_CONFIGS

DEEP_GEMM_MP32_FP8_CONFIGS = [
    GemmJitConfig(tile_m=128, tile_n=128, tile_k=256, stages=4, num_mma_warp_squads=1),
    GemmJitConfig(tile_m=128, tile_n=256, tile_k=128, stages=4, num_mma_warp_squads=2),
    GemmJitConfig(tile_m=256, tile_n=256, tile_k=128, stages=4, num_mma_warp_squads=4),
]

DEEP_GEMM_MP32_FP4_CONFIGS = [
    GemmJitConfig(tile_m=128, tile_n=128, tile_k=512, stages=4, num_mma_warp_squads=1),
    GemmJitConfig(tile_m=128, tile_n=256, tile_k=512, stages=2, num_mma_warp_squads=2),
    GemmJitConfig(tile_m=256, tile_n=256, tile_k=256, stages=4, num_mma_warp_squads=4),
]

DEEP_GEMM_FP8_FP4_CONFIGS = {
    (128, 128): GemmJitConfig(tile_m=128, tile_n=128, stages=10, num_mma_warp_squads=2),
    (128, 256): GemmJitConfig(tile_m=128, tile_n=256, stages=7, num_mma_warp_squads=4),
    (256, 128): GemmJitConfig(tile_m=256, tile_n=128, stages=6, num_mma_warp_squads=2),
    (256, 256): GemmJitConfig(tile_m=256, tile_n=256, stages=5, num_mma_warp_squads=4),
}


def _select_mp32_config(
    *,
    kind: str,
    gemm_type: str,
    config_m: int | None,
    config_n: int | None = None,
    alignment_m: int = 128,
    config: Optional[GemmJitConfig] = None,
    dtype_a: str = "e4m3",
) -> GemmJitConfig:
    if config is None:
        if kind == "fp8_fp4":
            if config_m is None or config_n is None:
                raise ValueError(
                    "config_m and config_n must be set when config is not provided"
                )
            if gemm_type == GEMM_TYPE_M_GROUPED_CONTIGUOUS:
                config_m = min(config_m, alignment_m)
            tile_m = 256 if config_m >= 256 else 128
            tile_n = 256 if config_n >= 256 else 128
            if dtype_a == "e2m1":
                # Reversed operands use the swapped entry's stages and consumer
                # squads, then restore the logical tile in the returned config.
                config = replace(
                    DEEP_GEMM_FP8_FP4_CONFIGS[(tile_n, tile_m)],
                    tile_m=tile_m,
                    tile_n=tile_n,
                )
            else:
                config = DEEP_GEMM_FP8_FP4_CONFIGS[(tile_m, tile_n)]
        else:
            if config_n is None:
                raise ValueError("config_n must be set for MP32 GEMM")
            if kind in ("bf16", "fp16"):
                configs = DEEP_GEMM_MP32_16BIT_CONFIGS
            elif kind == "fp8":
                configs = DEEP_GEMM_MP32_FP8_CONFIGS
            elif kind in ("fp4", "mtfp4"):
                configs = DEEP_GEMM_MP32_FP4_CONFIGS
            else:
                raise ValueError(f"Unsupported MP32 GEMM kind: {kind}")
            if (
                (
                    gemm_type in (GEMM_TYPE_NORMAL, GEMM_TYPE_M_GROUPED_MASKED)
                    or alignment_m == 256
                )
                and config_m is not None
                and config_m >= 256
                and config_n >= 256
            ):
                config = configs[-1]
            else:
                config = configs[0 if config_n < 256 else 1]
    return config


def _select_mp31_config(
    *,
    kind: str,
    gemm_type: str,
    config_m: int | None,
    alignment_m: int = 128,
    config: Optional[GemmJitConfig] = None,
) -> GemmJitConfig:
    """Apply MP31 defaults and pick the largest TileM <= M, or the first entry."""
    if config is not None:
        return config
    if config_m is None:
        raise ValueError("config_m must be set when config is not provided")
    if kind == "fp8" and gemm_type in (
        GEMM_TYPE_M_GROUPED_CONTIGUOUS,
        GEMM_TYPE_M_GROUPED_CONTIGUOUS_PSUM,
        GEMM_TYPE_M_GROUPED_MASKED,
    ):
        if alignment_m not in (128, 256):
            raise ValueError(f"alignment_m must be 128 or 256, got {alignment_m}")
        config_m = min(config_m, alignment_m)

    best = DEEP_GEMM_CONFIGS[0]
    for cfg in DEEP_GEMM_CONFIGS:
        if cfg.tile_m <= config_m:
            best = cfg
    return best


def select_deep_gemm_gemm_config(
    *,
    kind: str,
    gemm_type: str,
    config_m: int | None,
    config_n: int | None = None,
    alignment_m: int = 128,
    config: Optional[GemmJitConfig] = None,
    arch: str = "3.1",
    dtype_a: str = "e4m3",
) -> GemmJitConfig:
    if arch == "3.2":
        return _select_mp32_config(
            kind=kind,
            gemm_type=gemm_type,
            config_m=config_m,
            config_n=config_n,
            alignment_m=alignment_m,
            config=config,
            dtype_a=dtype_a,
        )
    elif arch == "3.1":
        return _select_mp31_config(
            kind=kind,
            gemm_type=gemm_type,
            config_m=config_m,
            alignment_m=alignment_m,
            config=config,
        )
    else:
        raise ValueError(f"Unsupported DeepGEMM architecture: {arch}")
