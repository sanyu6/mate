#pragma once
#ifndef MHC_KPARTS
#define MHC_KPARTS 10
#endif
#ifndef MHC_TACTIC
#define MHC_TACTIC 3
#endif
#ifndef MHC_TCE_USE_TL_GEMM_SS
#define MHC_TCE_USE_TL_GEMM_SS 1
#endif
#include <musa_runtime.h>
#include "mate/mega_moe/decode/fp4_fp4/mhc_tce_horizontal.hpp"

__device__ __noinline__ void mate_dsa_mhc_tce_horizontal_run_b24(
    int local,
    float* partial_mix,
    float* partial_sq,
    int* completion,
    const int64_t* descs_i64,
    const float* scale,
    const float* base,
    float* output,
    float rms_eps,
    float hc_eps,
    void* smem_base) {
  const auto* descs = reinterpret_cast<const MUtensorDescriptor*>(descs_i64);
  mate::mhc_tce_horizontal_b24::run<640, 10>(
      local, partial_mix, partial_sq, completion, descs[0], descs[1],
      scale, base, output, rms_eps, hc_eps, reinterpret_cast<char*>(smem_base));
}

__device__ __noinline__ void mate_dsa_mhc_tce_horizontal_run(
    int local,
    float* partial_mix,
    float* partial_sq,
    int* completion,
    const int64_t* descs_i64,
    const float* scale,
    const float* base,
    float* output,
    float rms_eps,
    float hc_eps,
    void* smem_base,
    int rows) {
  const auto* descs = reinterpret_cast<const MUtensorDescriptor*>(descs_i64);
  if (rows == 24) {
    mate::mhc_tce_horizontal_b24::run<640, 10>(
        local, partial_mix, partial_sq, completion, descs[0], descs[1],
        scale, base, output, rms_eps, hc_eps, reinterpret_cast<char*>(smem_base));
    return;
  }
  mate::mhc_tce_horizontal::run_le32<640, 10>(
      local, partial_mix, partial_sq, completion, descs[0], descs[1],
      scale, base, output, rms_eps, hc_eps, reinterpret_cast<char*>(smem_base), rows);
}
