#pragma once

#include <mutlass/mutlass.h>

#include <cstdint>
#include <mute/tensor_impl.hpp>
#include <type_traits>

namespace mate::deep_gemm {

enum class GemmType : int {
  Normal                           = 0,
  MGroupedContiguous               = 1,
  MGroupedMasked                   = 2,
  MGroupedContiguousWithPsumLayout = 3,
  Batched                          = 4,
};

enum class ScaleMode : int {
  Iterative  = 0,
  DualBuffer = 1,
};

enum class EpilogueType : int {
  Gemm       = 0,
  HeadSplits = 1,
  Quantize   = 2,
};

struct EpilogueGemm {
  MUTLASS_HOST_DEVICE static uint32_t apply_index_n(uint32_t n_idx) {
    return n_idx;
  }
};

template <uint32_t kLeft, uint32_t kMid, uint32_t kRight>
struct EpilogueHeadSplits : EpilogueGemm {
  static_assert(kLeft > 0, "EpilogueHeadSplits left split must be positive");
  static_assert(kRight > 0, "EpilogueHeadSplits right split must be positive");

  static constexpr uint32_t Left        = kLeft;
  static constexpr uint32_t Mid         = kMid;
  static constexpr uint32_t Right       = kRight;
  static constexpr uint32_t CompactHead = kLeft + kRight;

  MUTLASS_HOST_DEVICE static uint32_t apply_index_n(uint32_t n_idx) {
    return n_idx + (n_idx + kRight) / (kLeft + kRight) * kMid;
  }
};

// Encoding types are independent; scale storage packs low-N codes into low bits.
template <class ElementOutput_, class ElementScale_, int SFVectorSize_ = 32>
struct EpilogueQuantize : EpilogueGemm {
  using ElementOutput = ElementOutput_;
  using ElementScale  = ElementScale_;

  static constexpr int SFVectorSize = SFVectorSize_;
};

namespace detail {

template <int ScaleGranularityMN_, int ScaleGranularityK_>
struct InputScaleRecipe {
  static constexpr int  ScaleGranularityMN = ScaleGranularityMN_;
  static constexpr int  ScaleGranularityK  = ScaleGranularityK_;
  static constexpr bool IsPerRowK32        = ScaleGranularityMN == 1 && ScaleGranularityK == 32;

  static_assert(ScaleGranularityMN == 1 || (ScaleGranularityMN > 0 && ScaleGranularityMN % 4 == 0));
  static_assert(ScaleGranularityK > 0 && ScaleGranularityK % 32 == 0);
};

// Strides in scale elements for physical (MN block, K block, group) coordinates.
struct InputScaleStride {
  int64_t mn = 1, k = 0, group = 0;
};

template <class ElementSF, class Recipe>
struct ScaleFactorView {
  ElementSF const* ptr;
  InputScaleStride stride;
  int              extent_mn, extent_k;

  MUTLASS_DEVICE ScaleFactorView for_group(int group) const {
    return {ptr + int64_t(group) * stride.group, stride, extent_mn, extent_k};
  }

  template <class TileShape>
  MUTLASS_DEVICE auto get_tile(TileShape tile_shape, int mn_begin, int k_begin) const {
    using namespace mute;
    using GM = Int<Recipe::ScaleGranularityMN>;
    using GK = Int<Recipe::ScaleGranularityK>;

    auto blocks = make_layout(make_shape(make_shape(GM{}, ceil_div(int64_t(extent_mn), GM{})),
                                         make_shape(GK{}, ceil_div(int64_t(extent_k), GK{}))),
                              make_stride(make_stride(_0{}, stride.mn), make_stride(_0{}, stride.k)));
    // Apply the logical tile origin before mapping to physical blocks.
    auto origin = make_arithmetic_tuple(mn_begin, k_begin);
    return make_tensor(make_gmem_ptr(ptr), composition(blocks, origin, make_identity_layout(tile_shape)));
  }
};

template <GemmType kType>
struct GemmTensorGroupTraits {
  // Whether each logical tensor is physically stored with a leading group
  // dimension. MGroupedContiguous keeps A/D flattened over M while B is grouped.
  static constexpr bool kA      = kType == GemmType::MGroupedMasked || kType == GemmType::Batched;
  static constexpr bool kB      = kType != GemmType::Normal;
  static constexpr bool kD      = kA;
  static constexpr bool kScaleA = kA;
  static constexpr bool kScaleB = kB;
};

template <class T>
struct is_epilogue_head_splits : std::false_type {};

template <uint32_t Left, uint32_t Mid, uint32_t Right>
struct is_epilogue_head_splits<EpilogueHeadSplits<Left, Mid, Right>> : std::true_type {};

template <class T>
inline constexpr bool is_epilogue_head_splits_v = is_epilogue_head_splits<T>::value;

template <class T>
struct is_epilogue_quantize : std::false_type {};

template <class ElementOutput, class ElementScale, int SFVectorSize>
struct is_epilogue_quantize<EpilogueQuantize<ElementOutput, ElementScale, SFVectorSize>> : std::true_type {};

template <class T>
inline constexpr bool is_epilogue_quantize_v = is_epilogue_quantize<T>::value;

}  // namespace detail

}  // namespace mate::deep_gemm
