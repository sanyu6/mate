#pragma once

#include <mutlass/float8.h>
#include <mutlass/float_subbyte.h>
#include <mutlass/numeric_conversion.h>

#include <mute/atom/mma_atom.hpp>
#include <mute/tensor.hpp>
#include <mutlass/arch/barrier.hpp>

#include "mate/gemm/deep_gemm/gemm_type.hpp"

namespace mate::deep_gemm {

namespace detail {

struct QuantizedOutputArguments {
  uint32_t* ptr_scale      = nullptr;
  int64_t   stride_scale_m = 0;  // INT32 words, not bytes or logical scale elements.
  int64_t   stride_scale_n = 1;
  int64_t   stride_scale_g = 0;
};

template <class T>
struct QuantEncoding {
  static constexpr int   Bits     = mute::sizeof_bits_v<T>;
  static constexpr float MaxValue = mute::is_same_v<T, mutlass::float_e2m1_t>   ? 6.0f
                                    : mute::is_same_v<T, mutlass::float_e4m3_t> ? 448.0f
                                    : mute::is_same_v<T, mutlass::float_e5m2_t> ? 57344.0f
                                                                                : 0x1p127f;

  MUTLASS_HOST_DEVICE static float decode(uint8_t code) {
    return float(T::bitcast(code));
  }

  MUTLASS_DEVICE static uint8_t scale_code(float desired) {
    if constexpr (mute::is_same_v<T, mutlass::float_ue8m0_t>) {
      uint32_t bits = __float_as_uint(fminf(fmaxf(desired, 0x1p-127f), MaxValue));
      // Code zero represents 2^-127, a subnormal in FP32.
      return bits <= 0x00400000u ? 0 : uint8_t(((bits - 1u) >> 23) + 1u);
    } else {
      static_assert(mute::is_same_v<T, mutlass::float_e4m3_t>, "Output scales must be UE8M0 or E4M3");
      desired = fminf(fmaxf(desired, 0x1p-9f), MaxValue);
      if (desired < 0x1p-6f) {
        // Subnormal E4M3 scales are integer multiples of 2^-9.
        return uint8_t(__float2uint_ru(desired * 0x1p9f));
      }
      constexpr unsigned DroppedBits = 23 - 3;
      constexpr uint32_t RoundUpMask = (1u << DroppedBits) - 1u;
      constexpr uint32_t BiasAdjust  = (127u - 7u) << 3;
      return uint8_t(((__float_as_uint(desired) + RoundUpMask) >> DroppedBits) - BiasAdjust);
    }
  }

  MUTLASS_DEVICE static float inverse_scale(uint8_t code) {
    if constexpr (mute::is_same_v<T, mutlass::float_ue8m0_t>) {
      // 1 / 2^127 is subnormal; other reciprocals use only FP32 exponent bits.
      uint32_t bits = code == 254u ? 0x00400000u : (254u - code) << 23;
      return __uint_as_float(bits);
    } else {
      return 1.0f / decode(code);
    }
  }
};

template <class Policy, class TileShape, class TiledMma, bool UseTme>
class Mp32QuantEpilogue;

template <class ElementOutput, class ElementScale, int SFVectorSize, class TileShape_, class TiledMma_, bool UseTme>
class Mp32QuantEpilogue<EpilogueQuantize<ElementOutput, ElementScale, SFVectorSize>, TileShape_, TiledMma_, UseTme> {
 public:
  using TileShape = TileShape_;
  using TiledMma  = TiledMma_;
  using AtomShape = typename TiledMma::AtomShape_MNK;

  // The quad shuffle is valid for this SS accumulator thread/value mapping.
  using QuadAccumulatorLayout = mute::Layout<
      mute::Shape<
          mute::Shape<mute::_4, mute::_8, mute::_4>,
          mute::Shape<mute::_2, mute::Int<mute::size<1>(AtomShape{}) / 8>, mute::Int<mute::size<0>(AtomShape{}) / 32>>>,
      mute::Stride<mute::Stride<mute::Int<mute::size<0>(AtomShape{})>, mute::_1, mute::_8>,
                   mute::Stride<mute::Int<mute::size<0>(AtomShape{}) * 4>,
                                mute::Int<mute::size<0>(AtomShape{}) * 8>,
                                mute::_32>>>;
  static_assert(mute::is_same_v<typename TiledMma::AtomLayoutC_TV, QuadAccumulatorLayout>,
                "Quantization requires the MP32 SS quad accumulator layout");
  using OutputEncoding = QuantEncoding<ElementOutput>;
  using ScaleEncoding  = QuantEncoding<ElementScale>;

  static constexpr int AtomM            = mute::size<0>(AtomShape{});
  static constexpr int AtomN            = mute::size<1>(AtomShape{});
  static constexpr int OutputBits       = OutputEncoding::Bits;
  static constexpr int NumSquads        = mute::size(TiledMma{}) / mutlass::NumThreadsPerWarpSquad;
  static constexpr int NumBarriers      = UseTme ? NumSquads : 0;
  static constexpr int SubtileRows      = AtomM < 64 ? AtomM : 64;
  static constexpr int RowBytes         = AtomN * OutputBits / 8;
  static constexpr int SubtileBytes     = SubtileRows * RowBytes;
  static constexpr int ValuesPerGroup   = SFVectorSize / 4;
  static constexpr int ValuesPerSubtile = SubtileRows * AtomN / mutlass::NumThreadsPerWarpSquad;
  static_assert(AtomM == 32 || AtomM == 64 || AtomM == 128);
  static_assert(AtomN == 32 || AtomN == 64 || AtomN == 128);
  static_assert(SFVectorSize > 0 && SFVectorSize % 4 == 0 && AtomN % SFVectorSize == 0,
                "A quantization group must fit the SS atom's four-lane row partition");
  static_assert(OutputBits == 4 || OutputBits == 8);

  static constexpr bool UseSmemSwizzle = UseTme && AtomM == 128 && AtomN == 128 &&
                                         mute::is_same_v<ElementOutput, mutlass::float_e4m3_t> &&
                                         mute::is_same_v<ElementScale, mutlass::float_ue8m0_t>;

  using SmemTileShape      = mute::Shape<mute::Int<SubtileRows>, mute::Int<RowBytes>>;
  using SmemLayoutRowMajor = mute::Layout<SmemTileShape, mute::Stride<mute::Int<RowBytes>, mute::_1>>;
  using SmemSwizzle        = mute::Swizzle<3, 4, 3>;
  using SmemLayoutSwizzled = mute::ComposedLayout<SmemSwizzle, mute::smem_ptr_flag_bits<8>, SmemLayoutRowMajor>;
  using SmemLayout         = mute::conditional_t<UseSmemSwizzle, SmemLayoutSwizzled, SmemLayoutRowMajor>;

  // Align each squad's buffer to a full swizzle period.
  static constexpr int SmemAlignmentBytes =
      UseSmemSwizzle ? 1 << (SmemSwizzle::num_base + SmemSwizzle::num_bits + mute::abs(SmemSwizzle::num_shft)) : 128;
  static_assert(SubtileBytes % SmemAlignmentBytes == 0);

  using StoreStride = mute::Stride<int64_t, mute::_1, int64_t>;
  using TmeStore    = decltype(mute::make_tme_copy(
      mute::MP31_TME_STORE{},
      mute::make_tensor(mute::make_gmem_ptr(static_cast<uint8_t*>(nullptr)), mute::make_shape(0, 0, 0), StoreStride{}),
      SmemLayout{},
      SmemTileShape{}));
  struct TmeStorage {
    // Only final payload bytes are staged. No floating-point reduction buffer.
    alignas(SmemAlignmentBytes) uint8_t packed[NumSquads * SubtileBytes];
  };
  struct EmptyStorage {};
  using SharedStorage = mute::conditional_t<UseTme, TmeStorage, EmptyStorage>;

  struct Params {
    uint8_t*    ptr_d;
    StoreStride stride_d;

    QuantizedOutputArguments                            scale;
    mute::conditional_t<UseTme, TmeStore, mute::Int<0>> tme_store;
  };

  template <class Problem, class Stride>
  static Params to_underlying_arguments(Problem                  shape,
                                        ElementOutput*           ptr,
                                        Stride                   stride,
                                        QuantizedOutputArguments scale) {
    StoreStride byte_stride{
        int64_t(mute::get<0>(stride)) * OutputBits / 8, mute::_1{}, int64_t(mute::get<2>(stride)) * OutputBits / 8};
    auto store = [&]() {
      if constexpr (UseTme) {
        auto tensor = mute::make_tensor(
            mute::make_gmem_ptr(reinterpret_cast<uint8_t*>(ptr)),
            mute::make_shape(mute::get<0>(shape), int(mute::get<1>(shape)) * OutputBits / 8, mute::get<3>(shape)),
            byte_stride);
        return mute::make_tme_copy(mute::MP31_TME_STORE{}, tensor, SmemLayout{}, SmemTileShape{});
      } else {
        return mute::Int<0>{};
      }
    }();
    return {reinterpret_cast<uint8_t*>(ptr), byte_stride, scale, store};
  }

  MUTLASS_DEVICE static void initialize(int thread_idx, int barrier_base) {
    if constexpr (UseTme) {
      if (thread_idx < mutlass::NumThreadsPerWarp) {
        MUTLASS_PRAGMA_UNROLL
        for (int squad = 0; squad < NumSquads; ++squad) {
          mutlass::arch::AsyncBarrier(barrier_base + squad).init(mutlass::NumWarpsPerWarpSquad);
        }
      }
    }
  }

  MUTLASS_DEVICE Mp32QuantEpilogue(Params const& params, int barrier_base)
      : params_(params), barrier_base_(barrier_base) {
  }

  template <class Accum, class Coords>
  MUTLASS_DEVICE void store(Accum const&  accum,
                            Coords const& coords,
                            int           thread_idx,
                            int           m_base,
                            int           n_base,
                            int           group,
                            int           valid_m,
                            int           n,
                            char*         smem) {
    using namespace mute;
    static_assert(size(typename Accum::layout_type{}) == AtomM * AtomN / mutlass::NumThreadsPerWarpSquad,
                  "SS quantization requires one accumulator atom per squad");
    int      squad        = thread_idx / mutlass::NumThreadsPerWarpSquad;
    int      local_thread = thread_idx % mutlass::NumThreadsPerWarpSquad;
    int      quad_lane    = local_thread & 3;
    uint8_t* buffer       = nullptr;
    if constexpr (UseTme) {
      buffer = reinterpret_cast<TmeStorage*>(smem)->packed + squad * SubtileBytes;
    }

    auto tCsD_subtile = [&]() {
      if constexpr (UseSmemSwizzle) {
        auto sD          = make_tensor(make_smem_ptr(buffer), as_position_independent_swizzle_layout(SmemLayout{}));
        auto atom_mma    = make_tiled_mma(typename TiledMma::Atom{});
        auto tCsD        = atom_mma.get_thread_slice(local_thread).partition_C(sD);
        auto sD_subtiles = logical_divide(coalesce(tCsD), Int<ValuesPerSubtile>{});
        // Each accumulator subtile reuses the same shared-memory destination.
        return sD_subtiles(_, _0{});
      } else {
        return Int<0>{};
      }
    }();

    MUTLASS_PRAGMA_UNROLL
    for (int subtile = 0; subtile < AtomM / SubtileRows; ++subtile) {
      if constexpr (UseTme) {
        if (local_thread < mutlass::NumThreadsPerWarp) tme_store_wait();
        mutlass::arch::AsyncBarrier(barrier_base_ + squad).sync();
      }
      MUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < ValuesPerSubtile; j += ValuesPerGroup) {
        int   slot = subtile * ValuesPerSubtile + j;
        float values[ValuesPerGroup];
        float amax = 0.0f;
        MUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < ValuesPerGroup; ++i) {
          values[i] = float(accum(slot + i));
          amax      = fmaxf(amax, fabsf(values[i]));
        }
        // Every quad owns one row; lane i holds columns i, i+4, ...
        // Keep shuffles outside the output predicates, including tail rows.
        amax                  = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax                  = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        uint8_t code          = ScaleEncoding::scale_code(fmaxf(amax, 1e-4f) / OutputEncoding::MaxValue);
        float   inverse_scale = ScaleEncoding::inverse_scale(code);

        if constexpr (OutputBits == 8) {
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < ValuesPerGroup; ++i) {
            int           row = int(get<0>(coords(slot + i)));
            int           col = int(get<1>(coords(slot + i)));
            ElementOutput encoded(values[i] * inverse_scale);
            if (m_base + row < valid_m && n_base + col < n) {
              if constexpr (UseSmemSwizzle) {
                tCsD_subtile(j + i) = encoded.raw();
              } else {
                store_payload(encoded.raw(), row, col, m_base, n_base, group, buffer);
              }
            }
          }
        } else {
          // Eight FP4 codes fit in one register. One shuffle transfers the
          // adjacent lane's codes; even lanes own the completed output bytes.
          MUTLASS_PRAGMA_UNROLL
          for (int part = 0; part < ValuesPerGroup; part += 8) {
            constexpr int CodesPerRegister = ValuesPerGroup < 8 ? ValuesPerGroup : 8;
            uint32_t      packed           = 0;
            MUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < CodesPerRegister; ++i) {
              ElementOutput encoded(values[part + i] * inverse_scale);
              packed |= uint32_t(encoded.raw()) << (4 * i);
            }
            uint32_t adjacent = __shfl_xor_sync(0xffffffffu, packed, 1);
            MUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < CodesPerRegister; ++i) {
              int     row  = int(get<0>(coords(slot + part + i)));
              int     col  = int(get<1>(coords(slot + part + i)));
              uint8_t byte = uint8_t(((packed >> (4 * i)) & 15u) | (((adjacent >> (4 * i)) & 15u) << 4));
              if ((quad_lane & 1) == 0 && m_base + row < valid_m && n_base + col < n)
                store_payload(byte, row, col, m_base, n_base, group, buffer);
            }
          }
        }
        int row = m_base + int(get<0>(coords(slot)));
        int col = n_base + int(get<1>(coords(slot)));
        if (quad_lane == 0 && row < valid_m && col < n) store_scale(code, row, col, group);
      }
      if constexpr (UseTme) {
        mutlass::arch::AsyncBarrier(barrier_base_ + squad).sync();
        if (local_thread < mutlass::NumThreadsPerWarp) {
          int  squad_m    = int(get<0>(coords(0))) / AtomM;
          int  squad_n    = int(get<1>(coords(0))) / AtomN;
          auto sD         = make_tensor(make_smem_ptr(buffer), SmemLayout{});
          auto mD         = params_.tme_store.get_tme_tensor(make_shape(valid_m, n * OutputBits / 8, group + 1));
          auto tile_coord = make_coord(
              m_base / SubtileRows + squad_m * (AtomM / SubtileRows) + subtile, n_base / AtomN + squad_n, group);
          auto gD         = local_tile(mD, SmemTileShape{}, tile_coord);
          auto copy_slice = params_.tme_store.get_slice(Int<0>{});
          copy(params_.tme_store, copy_slice.partition_S(sD), copy_slice.partition_D(gD));
          tme_store_arrive();
        }
      }
    }
  }

  MUTLASS_DEVICE void tail(int thread_idx) const {
    if constexpr (UseTme) {
      if (thread_idx % mutlass::NumThreadsPerWarpSquad < mutlass::NumThreadsPerWarp) {
        mute::tme_store_wait();
      }
    }
  }

 private:
  MUTLASS_DEVICE void store_payload(
      uint8_t code, int row, int col, int m_base, int n_base, int group, uint8_t* buffer) const {
    if constexpr (UseTme) {
      unsigned const local_row = unsigned(row) & (SubtileRows - 1);
      unsigned const local_col = unsigned(col) & (AtomN - 1);

      buffer[local_row * RowBytes + local_col * OutputBits / 8] = code;
    } else {
      int64_t offset = int64_t(m_base + row) * mute::get<0>(params_.stride_d) +
                       int64_t(group) * mute::get<2>(params_.stride_d) + (n_base + col) * OutputBits / 8;
      params_.ptr_d[offset] = code;
    }
  }

  MUTLASS_DEVICE void store_scale(uint8_t code, int row, int col, int group) const {
    constexpr int CodesPerWord = sizeof(uint32_t);
    int           index        = col / SFVectorSize;
    auto          word         = params_.scale.ptr_scale + int64_t(row) * params_.scale.stride_scale_m +
                int64_t(group) * params_.scale.stride_scale_g +
                int64_t(index / CodesPerWord) * params_.scale.stride_scale_n;
    reinterpret_cast<uint8_t*>(word)[index % CodesPerWord] = code;
  }

  Params const& params_;
  int           barrier_base_;
};

}  // namespace detail
}  // namespace mate::deep_gemm
