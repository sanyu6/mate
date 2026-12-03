"""DeepGEMM configuration selection, independent of kernel compilation."""

from mate.jit.gemm.deep_gemm.heuristics.common import select_gemm_config
from mate.jit.gemm.deep_gemm.heuristics.config import GemmDesc, GemmJitConfig

__all__ = [
    "GemmDesc",
    "GemmJitConfig",
    "select_gemm_config",
]
