"""Architecture-independent configuration selection and legacy adaptation."""

from functools import lru_cache
from typing import Optional

from mate.jit.gemm.deep_gemm.heuristics.config import (
    ArchSpec,
    GemmConfig,
    GemmDesc,
    GemmJitConfig,
    LayoutInfo,
)
from mate.jit.gemm.deep_gemm.heuristics.legacy import select_deep_gemm_gemm_config
from mate.jit.gemm.deep_gemm.heuristics.mp32 import MP32ArchSpec, select_mp32_policy


_ARCH_SPECS: dict[str, type[ArchSpec]] = {"3.2": MP32ArchSpec}


@lru_cache(maxsize=4096)
def _get_best_config(desc: GemmDesc) -> Optional[GemmConfig]:
    """Select a plan after select_gemm_config validates architecture support."""
    spec = _ARCH_SPECS.get(desc.arch)
    if spec is MP32ArchSpec and desc.k % (32 // desc.get_mma_element_bits()):
        return None

    num_mps = spec.get_num_mps(desc)
    tme_aligned = desc.n % (4 if desc.dtype_d == "fp32" else 8) == 0
    if spec is MP32ArchSpec and tme_aligned:
        config = select_mp32_policy(desc, num_mps)
        if config is not None:
            return config
    if num_mps <= 0:
        return None

    best: Optional[GemmConfig] = None
    best_info: Optional[LayoutInfo] = None
    for layout in spec.get_layout_candidates(desc):
        storage = spec.get_storage_config(desc, layout)
        pipeline = spec.get_pipeline_config(desc, layout, storage)
        if pipeline is None:
            continue
        launch = spec.get_launch_config(desc, layout)
        config = GemmConfig(layout, storage, pipeline, launch)
        info = spec.get_layout_info(desc, config)
        if best_info is None or spec.compare(info, best_info):
            best, best_info = config, info
    return best


def select_gemm_config(
    desc: GemmDesc,
    config: Optional[GemmJitConfig] = None,
    *,
    alignment_m: int = 128,
) -> GemmJitConfig:
    """Select a descriptor-backed heuristic plan or apply legacy defaults."""
    spec = _ARCH_SPECS.get(desc.arch)
    if config is None and spec is not None and spec.supports(desc):
        best = _get_best_config(desc)
        if best is not None:
            return best.to_jit_config()

    return select_deep_gemm_gemm_config(
        kind=desc.kind,
        gemm_type=desc.gemm_type,
        config_m=desc.m,
        config_n=desc.n,
        alignment_m=alignment_m,
        arch=desc.arch,
        dtype_a=desc.dtype_a,
        config=config,
    )
