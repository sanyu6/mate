"""Lightweight MP32 MXFP8 block-scaled GEMM runner from MATE MR #937."""
from __future__ import annotations

from functools import lru_cache
import torch

from mate.jit.gemm.deep_gemm.heuristics import GemmDesc, select_gemm_config
from mate.jit.gemm.deep_gemm.heuristics.config import GEMM_TYPE_NORMAL
from mate.jit.gemm.deep_gemm.mp32_mxfp8_gemm import get_deep_gemm_gemm_module


@lru_cache(maxsize=64)
def _get_preset_launcher(ref_m: int, n: int, k: int, static_m: int = 0):
    desc = GemmDesc(
        arch="3.2",
        kind="fp8",
        gemm_type=GEMM_TYPE_NORMAL,
        m=ref_m,
        n=n,
        k=k,
        dtype_a="e4m3",
        dtype_b="e4m3",
        dtype_d="bf16",
        major_a_mode="K",
        major_b_mode="K",
        num_mps=48,
        physical_num_mps=48,
        scale_recipe_a=(1, 32),
        scale_recipe_b=(1, 32),
    )
    cfg = select_gemm_config(desc)
    # Compile dynamic-M (static_m=0, static_k=0) so one single .so serves all M in the bucket
    # with zero per-M JIT compilation overhead.
    name, mod = get_deep_gemm_gemm_module(
        kind="fp8",
        gemm_type=GEMM_TYPE_NORMAL,
        config_m=static_m,
        config_n=n,
        config_k=k,
        config=cfg,
        major_a_mode="K",
        major_b_mode="K",
        arch="3.2",
        dtype_a="e4m3",
        dtype_b="e4m3",
        output_dtype=torch.bfloat16,
        scale_recipe_a=(1, 32),
        scale_recipe_b=(1, 32),
    )
    use_ctas = cfg.grid_mode != "persistent"
    fn_name = f"{name}_with_ctas" if use_ctas else name
    fn = mod.get_function(fn_name)
    return fn, cfg.num_ctas if use_ctas else None


def select_mr937_preset(m: int, n: int, k: int, mp_count: int) -> tuple[int, int, int] | None:
    """Return (ref_m, n, k) if MR #937 preset beats both current MUTLASS and muDNN."""
    if not (1 <= m <= 64):
        return None
    is_38 = mp_count in (36, 38)
    is_40 = mp_count is not None and mp_count >= 40
    if not (is_38 or is_40):
        return None

    # wqkv_a (1792, 5120): wins across M<=32 on both 38MP (-4.5us) and 40MP (-9us)
    if (n, k) == (1792, 5120) and m <= 32:
        if is_38 or m >= 8:
            return (24, 1792, 5120)
        return None

    # wo_b (5120, 8192):
    #   38MP: wins across M=1..64 (-4..5.2us)
    #   40MP: wins on M%4!=0 (M<=32, -4..4.7us) and M=33..64 (-4..4.3us); muDNN wins on M%4==0, M<=32
    if (n, k) == (5120, 8192):
        if m <= 32:
            if is_38 or (m % 4 != 0):
                return (24, 5120, 8192)
            return None
        return (33, 5120, 8192)

    # engram / wq_b (25600, 6144): 38MP wins across M<=32 (-4..6.4us)
    if (n, k) == (25600, 6144) and is_38 and m <= 32:
        return (24, 25600, 6144)

    # shared_down (5120, 2304): wins on M<=32 on 38MP (-1..14.8us) and M%4!=0 or M==24 on 40MP
    if (n, k) == (5120, 2304) and m <= 32:
        if is_38 or (m % 4 != 0) or m == 24:
            return (24, 5120, 2304)
        return None

    # shared_up (4608, 5120): wins on 40MP (-7..18us) and 38MP M%4!=0 or M==24
    if (n, k) == (4608, 5120) and m <= 32:
        if is_40 or (m % 4 != 0) or m == 24:
            return (24, 4608, 5120)
        return None

    return None


def run_mr937_mxfp8(
    x: torch.Tensor,
    w: torch.Tensor,
    xs: torch.Tensor,
    ws: torch.Tensor,
    preset_key: tuple[int, int, int],
    mp_count: int,
) -> torch.Tensor:
    """Run MR #937 block-scaled GEMM on 2D (M, K) x (N, K) -> (M, N) BF16."""
    m, k = x.shape
    n = w.shape[0]
    ref_m, pn, pk = preset_key
    fn, num_ctas = _get_preset_launcher(ref_m, n, k, m if m == ref_m else 0)

    # Zero-copy fast path for 4-row aligned _musa_sfb_pair (q_buf, sf_buf).
    sfb_pair = getattr(x, "_musa_sfb_pair", None)
    m_pad = ((m + 3) // 4) * 4
    if (
        sfb_pair is not None
        and len(sfb_pair) == 2
        and sfb_pair[0].shape == (m_pad, k)
        and sfb_pair[1].shape == (k // 32, m_pad)
        and (m_pad <= 32 if ref_m <= 32 else m_pad <= 64)
    ):
        a2 = sfb_pair[0]
        sa2 = sfb_pair[1].t()
        out_pad = torch.empty((m_pad, n), device=x.device, dtype=torch.bfloat16)
        if num_ctas is not None:
            fn(num_ctas, a2, sa2, w, ws, out_pad, None, m_pad, mp_count)
        else:
            fn(a2, sa2, w, ws, out_pad, None, m_pad, mp_count)
        return out_pad[:m]

    xs_mn = xs if xs.stride() == (1, m) else xs.t().contiguous().t()
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    if num_ctas is not None:
        fn(num_ctas, x, xs_mn, w, ws, out, None, m, mp_count)
    else:
        fn(x, xs_mn, w, ws, out, None, m, mp_count)
    return out
