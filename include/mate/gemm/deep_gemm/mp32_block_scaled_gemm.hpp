#pragma once

#include <mutlass/epilogue/thread/linear_combination.h>
#include <mutlass/gemm/gemm_enumerated_types.h>
#include <mutlass/numeric_conversion.h>

#include <mute/atom/copy_traits_mp32_tme.hpp>
#include <mute/tensor.hpp>
#include <mutlass/gemm/collective/collective_builder.hpp>
#include <mutlass/gemm/kernel/persistent_tile_scheduler.hpp>

#include "mate/gemm/deep_gemm/gemm_type.hpp"
#include "mate/gemm/deep_gemm/mp31_scheduler.hpp"
#include "mate/gemm/deep_gemm/mp32_quant_epilogue.hpp"
#include "mate/gemm/deep_gemm/mp32_tme_epilogue.hpp"

namespace mate::deep_gemm {

using namespace mute;

struct Mp32BlockScaledDirectN {};
struct Mp32BlockScaledDirectMN {};
template <int MTilesPerGroup>
struct Mp32BlockScaledPersistentMGroup {
  static_assert(MTilesPerGroup == 1 || MTilesPerGroup == 2 || MTilesPerGroup == 4, "A persistent M group contains 1, 2, or 4 M tiles");
  static constexpr int MGroupSize = MTilesPerGroup;
};

namespace detail {

// Direct CTAs own one output tile. Persistent CTAs advance by one grid wave.
template <int BlockM, int BlockN, class TileSchedulerTag, class StaticProblemShape = Shape<_0, _0, _0>>
class Mp32BlockScaledTileSchedule {
  static constexpr bool IsDirectN           = is_same_v<TileSchedulerTag, Mp32BlockScaledDirectN>;
  static constexpr bool IsDirectMN          = is_same_v<TileSchedulerTag, Mp32BlockScaledDirectMN>;
  static constexpr int64_t StaticMTileCount = ceil_div(int64_t(size<0>(StaticProblemShape{})), int64_t(BlockM));
  static constexpr int64_t StaticNTileCount = ceil_div(int64_t(size<1>(StaticProblemShape{})), int64_t(BlockN));
  // One grid wave may be added to the last valid tile before the bounds check.
  static constexpr bool HasStatic32BitTileGrid = (StaticMTileCount * StaticNTileCount <= INT32_MAX) && (size<2>(StaticProblemShape{}) > 0);
  using TileIndex                              = conditional_t<HasStatic32BitTileGrid, uint32_t, uint64_t>;
  using PersistentScheduler                    = mutlass::gemm::kernel::detail::PersistentTileScheduler;

 public:
  using WorkTileInfo = PersistentScheduler::WorkTileInfo;
  using Params       = dim3;
  struct Arguments {};

  static bool
  can_implement(int m, int n) {
    if constexpr (IsDirectN) {
      return m <= BlockM;
    } else if constexpr (IsDirectMN) {
      return int64_t(n) <= int64_t(BlockN) * 65535;  // Maximum grid.y.
    } else {
      return ceil_div(int64_t(m), int64_t(BlockM)) % TileSchedulerTag::MGroupSize == 0;
    }
  }

  template <class ProblemShape, class TileShape>
  static Params
  to_underlying_arguments(ProblemShape problem_shape, TileShape tile_shape, mutlass::KernelHardwareInfo const&, Arguments) {
    return PersistentScheduler::get_tiled_cta_shape_mnl(problem_shape, tile_shape);
  }

  static dim3
  get_grid_shape(Params const& tile_grid_shape) {
    if constexpr (IsDirectN)
      return dim3(tile_grid_shape.y, 1, 1);
    return dim3(tile_grid_shape.x, tile_grid_shape.y, 1);
  }

  MUTLASS_DEVICE explicit
  Mp32BlockScaledTileSchedule(Params const& tile_grid_shape) : tile_grid_shape_(tile_grid_shape), linear_tile_id_(blockIdx.x) {
  }

  MUTLASS_DEVICE WorkTileInfo
  get_work_tile_info() const {
    if constexpr (IsDirectN || IsDirectMN) {
      return WorkTileInfo::invalid_work_tile();
    } else {
      TileIndex const n_tile_count = HasStatic32BitTileGrid ? TileIndex(StaticNTileCount) : TileIndex(tile_grid_shape_.y);
      TileIndex const tile_count   = HasStatic32BitTileGrid
                                     ? TileIndex(StaticMTileCount * StaticNTileCount)
                                     : TileIndex(tile_grid_shape_.x) * n_tile_count;
      if (linear_tile_id_ >= tile_count)
        return WorkTileInfo::invalid_work_tile();
      // Vary M within its group first, then N, then the group of M tiles.
      constexpr int m_tiles_per_group = TileSchedulerTag::MGroupSize;
      auto linear_group_column_id     = linear_tile_id_ / m_tiles_per_group;
      return {int((linear_group_column_id / n_tile_count) * m_tiles_per_group + linear_tile_id_ % m_tiles_per_group),
              int(linear_group_column_id % n_tile_count), 0, true};
    }
  }

  MUTLASS_DEVICE WorkTileInfo
  initial_work_tile_info() const {
    if constexpr (IsDirectN) {
      return {0, int(blockIdx.x), 0, true};
    } else if constexpr (IsDirectMN) {
      int n_tile_id = int(blockIdx.y);
      if constexpr (HasStatic32BitTileGrid && StaticMTileCount == 1)
        return {0, n_tile_id, 0, true};
      int m_tile_id = (n_tile_id & 1) ? int(gridDim.x) - 1 - int(blockIdx.x) : int(blockIdx.x);
      return {m_tile_id, n_tile_id, 0, true};
    } else {
      return get_work_tile_info();
    }
  }

  MUTLASS_DEVICE void
  advance_to_next_work() {
    if constexpr (!(IsDirectN || IsDirectMN))
      linear_tile_id_ += gridDim.x;
  }

 private:
  Params tile_grid_shape_;
  TileIndex linear_tile_id_;
};

}  // namespace detail

namespace arch {

using PackedBf16Registers16 = int __attribute__((ext_vector_type(16)));
using GlobalI32             = int __attribute__((address_space(1)));

extern "C" __device__ void mp32_lsu_store_2d_i32x16(PackedBf16Registers16, GlobalI32*, int, int, int) __asm__("llvm.musa.lsu.st.2d.v16i32.i32");

MUTLASS_DEVICE void
store(mutlass::bfloat16_t* output_ptr, PackedBf16Registers16 packed_bf16_pairs) {
  // MTCC 5.3 emits separate row stores for ordinary writes to these eight 8-byte rows.
  mp32_lsu_store_2d_i32x16(packed_bf16_pairs, (GlobalI32*)output_ptr, 8, 8, 32);
}

}  // namespace arch

enum class Mp32BlockScaledStore { RegisterToGlobalElementwise, LsuBf16x8, Tme, PermuteN };

template <int FixedKTileCount = 0, int KTilesPerLoadGroup = 1>
struct Mp32TmeLoadKUnroll {
  static_assert(FixedKTileCount >= 0 && KTilesPerLoadGroup > 0 &&
                    (FixedKTileCount == 0 ? KTilesPerLoadGroup == 1 : FixedKTileCount % KTilesPerLoadGroup == 0),
                "TME groups must divide the fixed K tile count and use width one for dynamic K");
  static constexpr int StaticKTiles   = FixedKTileCount;
  static constexpr int KTilesPerGroup = KTilesPerLoadGroup;
};

enum class Mp32ScaleLoad { DoubleBuffered, PreloadAll };

template <int FixedKTileCount, Mp32ScaleLoad ScaleLoadModeA, Mp32ScaleLoad ScaleLoadModeB = ScaleLoadModeA>
struct Mp32ScaleLoadPolicy {
  static constexpr int StaticKTiles = FixedKTileCount;
  template <mutlass::gemm::Operand OperandId>
  static constexpr Mp32ScaleLoad Mode = OperandId == mutlass::gemm::Operand::kA ? ScaleLoadModeA : ScaleLoadModeB;
  static_assert(FixedKTileCount >= 0 &&
                    (FixedKTileCount > 0 || (ScaleLoadModeA == Mp32ScaleLoad::DoubleBuffered && ScaleLoadModeB == Mp32ScaleLoad::DoubleBuffered)),
                "Preloading scales requires a positive static K tile count");
};

template <int FixedKTileCount = 0>
using Mp32DoubleBufferedScales = Mp32ScaleLoadPolicy<FixedKTileCount, Mp32ScaleLoad::DoubleBuffered>;

template <int FixedKTileCount>
using Mp32PreloadAllScales = Mp32ScaleLoadPolicy<FixedKTileCount, Mp32ScaleLoad::PreloadAll>;

namespace collective {

template <class OperandFormatA,
          class OperandFormatB,
          class StrideA,
          class StrideB,
          class TileShape,
          uint32_t PipelineStages,
          int RequestedInstructionM,
          int RequestedInstructionN,
          Mp32BlockScaledStore OutputStoreMode,
          class ScaleRecipeA,
          class ScaleRecipeB,
          TME::CacheHint TmeBOuterCacheHint = TME::CacheHint::CACHE_NORMAL,
          class TmeLoadPolicy = Mp32TmeLoadKUnroll<>>
class Mp32BlockScaledMainloop {
  using Operand               = mutlass::gemm::Operand;
  static constexpr int BlockM = size<0>(TileShape{});
  static constexpr int BlockN = size<1>(TileShape{});
  static constexpr int BlockK = size<2>(TileShape{});

  using DataElementA       = typename OperandFormatA::DataType;
  using DataElementB       = typename OperandFormatB::DataType;
  using ScaleElementA      = typename OperandFormatA::ScaleFactorType;
  using ScaleElementB      = typename OperandFormatB::ScaleFactorType;
  using ScaleViewA         = detail::ScaleFactorView<ScaleElementA, ScaleRecipeA>;
  using ScaleViewB         = detail::ScaleFactorView<ScaleElementB, ScaleRecipeB>;
  using ElementAccumulator = float;

  static constexpr int AlignmentElementsA = 32 / sizeof_bits_v<DataElementA>;
  static constexpr int AlignmentElementsB = 32 / sizeof_bits_v<DataElementB>;

  using KernelSchedule    = mutlass::gemm::KernelTmeWarpSpecializedMp32;
  using CollectiveBuilder = mutlass::gemm::collective::CollectiveBuilder<mutlass::arch::Mp32, mutlass::arch::OpClassBlockScaledTensorOp,
                                                                         OperandFormatA, StrideA, AlignmentElementsA, OperandFormatB, StrideB,
                                                                         AlignmentElementsB, ElementAccumulator, TileShape, Shape<_1, _1, _1>,
                                                                         mutlass::gemm::collective::StageCount<PipelineStages>, KernelSchedule>;

  static constexpr auto MajorA = mutlass::gemm::detail::is_major<1, StrideA>() ? TCE::Major::K : TCE::Major::MN;
  static constexpr auto MajorB = mutlass::gemm::detail::is_major<1, StrideB>() ? TCE::Major::K : TCE::Major::MN;
  // K remains builder-selected; the current mainloop consumes one TileK slice per stage.
  using SqmmaOp = decltype(MP32::SQMMA::ss_op_selector<DataElementA, DataElementB, ElementAccumulator, ScaleElementA, TileShape,
                                                       MajorA, MajorB, Int<RequestedInstructionM == 0 ? 128 : RequestedInstructionM>,
                                                       Int<RequestedInstructionN == 0 ? 128 : RequestedInstructionN>>());
  using SqmmaTiledMma   = decltype(mutlass::gemm::collective::detail::make_sqmma_tiled_mma<TileShape, SqmmaOp>());
  using SmemLayoutAtomA = decltype(mutlass::gemm::collective::detail::mp32_ss_smem_selector_A<MajorA, DataElementA, SqmmaOp, TileShape>());
  using SmemLayoutAtomB = decltype(mutlass::gemm::collective::detail::mp32_ss_smem_selector_B<MajorB, DataElementB, SqmmaOp, TileShape>());
  using CollectiveMma   = mutlass::gemm::collective::CollectiveMma<typename CollectiveBuilder::DispatchPolicy,
                                                                   TileShape, tuple<DataElementA, ScaleElementA>,
                                                                   tuple<StrideA, typename CollectiveBuilder::LayoutSFA>,
                                                                   tuple<DataElementB, ScaleElementB>,
                                                                   tuple<StrideB, typename CollectiveBuilder::LayoutSFB>, SqmmaTiledMma,
                                                                   typename CollectiveBuilder::GmemTiledCopyA, SmemLayoutAtomA, void, identity,
                                                                   typename CollectiveBuilder::GmemTiledCopyB, SmemLayoutAtomB, void, identity>;

  using SqmmaInstructionShape = typename SqmmaTiledMma::AtomShape_MNK;
  static_assert(RequestedInstructionM == 0 || size<0>(SqmmaInstructionShape{}) == RequestedInstructionM,
                "The selected SQMMA instruction must match the requested M extent");
  static_assert(RequestedInstructionN == 0 || size<1>(SqmmaInstructionShape{}) == RequestedInstructionN,
                "The selected SQMMA instruction must match the requested N extent");
  static_assert(RequestedInstructionM != 0 || RequestedInstructionN != 0 || is_same_v<CollectiveMma, typename CollectiveBuilder::CollectiveOp>,
                "Automatic instruction selection must match the MUTLASS collective builder");

  static_assert(OutputStoreMode != Mp32BlockScaledStore::PermuteN ||
                    (sizeof_bits_v<DataElementB> == 8 && MajorB == TCE::Major::K && is_same_v<ScaleRecipeB, detail::InputScaleRecipe<1, 32>>),
                "PermuteN requires K-major MXFP8 B with per-row K32 scales");
  struct SqmmaColumnOrder {};
  struct PermutedColumnOrder {};
  using BColumnOrder = conditional_t<OutputStoreMode == Mp32BlockScaledStore::PermuteN, PermutedColumnOrder, SqmmaColumnOrder>;

  // The B descriptor, SFB thread partition and output coordinates share this column order.
  static auto
  make_logical_n_mma(SqmmaColumnOrder, SqmmaTiledMma mma) {
    return mma;
  }

  template <class MmaAtom, class SquadLayout, class TilePermutation>
  static auto
  make_logical_n_mma(PermutedColumnOrder, TiledMMA<MmaAtom, SquadLayout, TilePermutation>) {
    constexpr int InstructionN = size<1>(SqmmaInstructionShape{});
    constexpr int NThreadSpan  = decltype(MP32::detail::deduce_mma_n_thread_span<MmaAtom>())::value;
    static_assert(InstructionN % (NThreadSpan * 4) == 0,
                  "The instruction N extent must contain whole four-column groups for every lane in the N span");
    auto permuted_n_layout = make_layout(make_shape(make_shape(Int<NThreadSpan>{}, _4{}), Int<InstructionN / (NThreadSpan * 4)>{}),
                                         make_stride(make_stride(_4{}, _1{}), Int<NThreadSpan * 4>{}));
    return make_tiled_mma(MmaAtom{}, SquadLayout{}, make_tile(_, permuted_n_layout, _));
  }

 public:
  using TiledMma                          = SqmmaTiledMma;
  using TiledMmaForLogicalN               = decltype(make_logical_n_mma(BColumnOrder{}, TiledMma{}));
  using Pipeline                          = typename CollectiveMma::MainloopPipelineData;
  using PipelineState                     = typename Pipeline::PipelineState;
  using SharedStorage                     = typename CollectiveMma::SharedStorage;
  static constexpr int NumMmaWarpSquads   = CollectiveMma::NumTCEWarpSquads;
  static constexpr int NumBarriers        = CollectiveMma::NumBarriers;
  static constexpr int SmemAlignmentBytes = CollectiveMma::SmemAlignmentBytes;

  struct Arguments {
    typename CollectiveMma::Arguments collective_args;
    detail::InputScaleStride scale_stride_a, scale_stride_b;
  };

 private:
  template <class TensorB>
  static auto
  make_tme_load_b(SqmmaColumnOrder, TensorB const& gmem_b) {
    return make_tme_copy<typename CollectiveMma::TmeInternalElementB, TME::CacheHint::CACHE_NORMAL,
                         TmeBOuterCacheHint>(typename CollectiveBuilder::GmemTiledCopyB{}, gmem_b,
                                             take<0, 2>(typename CollectiveMma::SmemLayoutB{}), select<1, 2>(TileShape{}));
  }

  template <class TensorB>
  static auto
  make_tme_load_b(PermutedColumnOrder, TensorB const& gmem_b) {
    return make_tme_copy<void, TME::CacheHint::CACHE_NORMAL, TmeBOuterCacheHint>(typename CollectiveBuilder::GmemTiledCopyB{}, gmem_b,
                                                                                 take<0, 2>(typename CollectiveMma::SmemLayoutB{}),
                                                                                 select<1, 2>(TileShape{}), TiledMmaForLogicalN{});
  }

  static auto
  make_tme_load_b(Arguments const& args, int n, int k, int num_groups) {
    auto gmem_b = make_tensor(args.collective_args.ptr_B, make_layout(make_shape(n, k, num_groups), args.collective_args.dB));
    return make_tme_load_b(BColumnOrder{}, gmem_b);
  }

  MUTLASS_DEVICE static auto
  make_smem_operands(char* smem) {
    auto& storage = *reinterpret_cast<SharedStorage*>(smem);
    return make_tuple(make_tensor(make_smem_ptr(storage.smem_A.begin()), typename CollectiveMma::SmemLayoutA{}),
                      make_tensor(make_smem_ptr(storage.smem_B.begin()), typename CollectiveMma::SmemLayoutB{}));
  }

 public:
  struct Params {
    typename CollectiveMma::Params::TME_A tme_load_a;
    decltype(make_tme_load_b(declval<Arguments>(), 0, 0, 0)) tme_load_b;
    ScaleViewA scale_view_a;
    ScaleViewB scale_view_b;
  };

  template <class ScaleLoadPolicy, class StaticProblemShape = void>
  class Mp32BlockScaledLoadScale {
    // SQMMA takes four scale bytes per register, including when the source broadcasts over rows.
    template <class ScaleElement, class RegisterLayout>
    struct ScaleRegisters {
      static_assert(sizeof(ScaleElement) == 1 && cosize(RegisterLayout{}) % 4 == 0, "Each SQMMA scale register holds four one-byte scales");
      uint32_t packed_scale_words[cosize(RegisterLayout{}) / 4];

      // MTCC 5.3 can assign overlapping SQMMA scale and accumulator registers without this constraint.
      MUTLASS_DEVICE void
      keep_packed() {
        MUTLASS_PRAGMA_UNROLL
        for (auto& scale_word : packed_scale_words)
          asm volatile("" : "+R"(scale_word)::"memory");
      }

      MUTLASS_DEVICE auto
      tensor() {
        return make_tensor(recast_ptr<ScaleElement>(packed_scale_words), RegisterLayout{});
      }
      MUTLASS_DEVICE auto
      tensor() const {
        return make_tensor(recast_ptr<ScaleElement const>(packed_scale_words), RegisterLayout{});
      }
    };

    template <class ThreadScaleTiles, class BoundsDescriptor, class ScaleFragment>
    struct ScaleSource {
      using RegisterFragment = ScaleFragment;
      ThreadScaleTiles thread_tiles;
      BoundsDescriptor gmem_bounds;
    };

    template <class ScaleTensor, class ThreadMma>
    MUTLASS_DEVICE static auto
    partition_scale(C<Operand::kA>, ScaleTensor const& scale_tensor, ThreadMma const& thread_mma) {
      return MP32::BLOCKSCALED::partition_SFA(scale_tensor, thread_mma);
    }

    template <class ScaleTensor, class ThreadMma>
    MUTLASS_DEVICE static auto
    partition_scale(C<Operand::kB>, ScaleTensor const& scale_tensor, ThreadMma const& thread_mma) {
      return MP32::BLOCKSCALED::partition_SFB(scale_tensor, thread_mma);
    }

    // When StaticProblemShape is void, use the runtime scale extents and strides
    // with the operand's compile-time scale block dimensions.
    template <class OperandTag, class ScaleElement, class ScaleRecipe>
    MUTLASS_DEVICE static auto
    make_scale_layout(OperandTag, detail::ScaleFactorView<ScaleElement, ScaleRecipe> const& scale_view, false_type) {
      using RowsPerScale    = Int<ScaleRecipe::ScaleGranularityMN>;
      using KValuesPerScale = Int<ScaleRecipe::ScaleGranularityK>;
      return make_layout(make_shape(make_shape(RowsPerScale{}, ceil_div(int64_t(scale_view.extent_mn), RowsPerScale{})),
                                    make_shape(KValuesPerScale{}, ceil_div(int64_t(scale_view.extent_k), KValuesPerScale{}))),
                         make_stride(make_stride(_0{}, conditional_return<(RowsPerScale::value == 1)>(_1{}, scale_view.stride.mn)),
                                     make_stride(_0{}, scale_view.stride.k)));
    }

    // For a fixed problem shape with per-row K32 scales, each K32 group stores
    // M consecutive scale bytes for A or N consecutive scale bytes for B.
    template <class OperandTag, class ScaleElement, class ScaleRecipe>
    MUTLASS_DEVICE static auto
    make_scale_layout(OperandTag, detail::ScaleFactorView<ScaleElement, ScaleRecipe> const&, true_type) {
      static_assert(ScaleRecipe::IsPerRowK32, "The fixed scale layout requires one scale per row per 32 K elements");
      auto operand_rows = get<(OperandTag::value == Operand::kA ? 0 : 1)>(StaticProblemShape{});
      auto problem_k    = get<2>(StaticProblemShape{});
      return make_layout(make_shape(operand_rows, make_shape(_32{}, ceil_div(problem_k, _32{}))), make_stride(_1{}, make_stride(_0{}, operand_rows)));
    }

    template <class OperandTag, class TileRows, class ScaleElement, class ScaleRecipe, class ThreadMma>
    MUTLASS_DEVICE static auto
    make_scale_source(OperandTag operand_tag,
                      TileRows tile_rows,
                      detail::ScaleFactorView<ScaleElement, ScaleRecipe> const& scale_view,
                      int mn_tile_id,
                      ThreadMma const& thread_mma) {
      auto gmem_scales = make_tensor(make_gmem_ptr(scale_view.ptr),
                                     make_scale_layout(operand_tag, scale_view, bool_constant<!is_void_v<StaticProblemShape>>{}));
      auto gmem_bounds        = make_robust_desc(scale_view.ptr, cosize(gmem_scales.layout()));
      auto scale_tiles        = local_tile(gmem_scales, make_shape(tile_rows, Int<BlockK>{}), make_coord(mn_tile_id, _));
      auto thread_scale_tiles = partition_scale(operand_tag, scale_tiles, thread_mma);

      // SQMMA consumes one scale per row and K32 even when the source broadcasts a scale.
      constexpr int InstructionK = size<2>(SqmmaInstructionShape{});
      static_assert(InstructionK % 32 == 0, "The SQMMA instruction K extent must contain whole 32-element scale groups");
      auto sqmma_scale_layout = make_layout(make_shape(tile_rows, make_shape(_32{}, Int<InstructionK / 32>{})),
                                            make_stride(_1{}, make_stride(_0{}, tile_rows)));
      using ScaleRegisterLayout = decltype(make_fragment_like(partition_scale(operand_tag, make_coord_tensor(sqmma_scale_layout),
                                                                              thread_mma).layout()));
      return ScaleSource<decltype(thread_scale_tiles), decltype(gmem_bounds), ScaleRegisters<ScaleElement, ScaleRegisterLayout>>{thread_scale_tiles,
                                                                                                                                 gmem_bounds};
    }

    // A bare tile view is only supplied when every scale byte is in bounds.
    template <class GmemScales, class RegisterScales>
    MUTLASS_DEVICE static void
    load_scale(SqmmaColumnOrder, GmemScales const& gmem_scales, RegisterScales register_scales) {
      copy(Copy_Atom<UniversalCopy<uint32_t>, typename RegisterScales::value_type>{}, gmem_scales, register_scales);
    }

    template <class GmemScales, class RegisterScales>
    MUTLASS_DEVICE static void
    load_scale(PermutedColumnOrder, GmemScales const& gmem_scales, RegisterScales register_scales) {
      auto register_byte_coords = right_inverse(register_scales.layout());
      MUTLASS_PRAGMA_UNROLL
      for (int byte_id = 0; byte_id < cosize(register_scales.layout()); ++byte_id)
        register_scales(register_byte_coords(byte_id)) = gmem_scales(register_byte_coords(byte_id));
    }

    template <class GmemScales, class RegisterScales, class BoundsDescriptor>
    MUTLASS_DEVICE static void
    load_scale(SqmmaColumnOrder, _1, GmemScales const& gmem_scales, RegisterScales register_scales, BoundsDescriptor const& gmem_bounds) {
      copy(Copy_Atom<MP31_ROBUST_LOAD<uint32_t>, typename RegisterScales::value_type>{}.with(gmem_bounds), gmem_scales, register_scales);
    }

    template <class GmemScales, class RegisterScales, class BoundsDescriptor>
    MUTLASS_DEVICE static void
    load_scale(PermutedColumnOrder, _1, GmemScales const& gmem_scales, RegisterScales register_scales, BoundsDescriptor const& gmem_bounds) {
      // The bytes of a register come from different logical columns.
      auto register_byte_coords = right_inverse(register_scales.layout()).compose(make_layout(make_shape(_1{}, cosize(register_scales.layout()))));
      copy(Copy_Atom<MP31_ROBUST_LOAD<uint8_t>, typename RegisterScales::value_type>{}.with(gmem_bounds),
           gmem_scales.compose(register_byte_coords), register_scales.compose(register_byte_coords));
    }

    template <int RowsPerScale, class GmemScales, class RegisterScales, class BoundsDescriptor>
    MUTLASS_DEVICE static void
    load_scale(SqmmaColumnOrder,
               Int<RowsPerScale>,
               GmemScales const& gmem_scales,
               RegisterScales register_scales,
               BoundsDescriptor const& gmem_bounds) {
      static_assert(RowsPerScale > 0 && RowsPerScale % 4 == 0,
                    "The row group must contain a positive multiple of four rows to broadcast one scale per register");
      auto register_byte_coords = right_inverse(register_scales.layout());
      auto register_words       = recast<uint32_t>(coalesce(register_scales.compose(register_byte_coords)));
      auto first_byte_per_word  = make_layout(make_shape(_1{}, size(register_words)), make_stride(_0{}, _4{}));
      auto gmem_scale_bytes     = make_tensor(recast_ptr<uint8_t const>(gmem_scales.data()), gmem_scales.layout())
                                  .compose(register_byte_coords)
                                  .compose(first_byte_per_word);
      auto scale_bytes = make_tensor<uint8_t>(shape(gmem_scale_bytes));
      copy(Copy_Atom<MP31_ROBUST_LOAD<uint8_t>, uint8_t>{}.with(gmem_bounds), gmem_scale_bytes, scale_bytes);
      MUTLASS_PRAGMA_UNROLL
      for (int word_id = 0; word_id < size(register_words); ++word_id) {
        uint32_t broadcast_scale = scale_bytes(word_id);
        broadcast_scale |= broadcast_scale << 8;
        register_words(word_id) = broadcast_scale | (broadcast_scale << 16);
      }
    }

   public:
    template <class TileCoord>
    MUTLASS_DEVICE static auto
    partition_scales(Params const& params, TileCoord const& block_coord, int mma_thread_id) {
      auto group_id       = get<3>(block_coord);
      auto scale_source_a = make_scale_source(C<Operand::kA>{}, Int<BlockM>{}, params.scale_view_a.for_group(group_id),
                                              get<0>(block_coord), TiledMma{}.get_thread_slice(mma_thread_id));
      auto scale_source_b = make_scale_source(C<Operand::kB>{}, Int<BlockN>{}, params.scale_view_b.for_group(group_id),
                                              get<1>(block_coord), TiledMmaForLogicalN{}.get_thread_slice(mma_thread_id));
      return make_tuple(scale_source_a, scale_source_b);
    }

    template <Operand OperandId, class ScaleEngine, class ScaleLayout, class RegisterFragment>
    MUTLASS_DEVICE static void
    load_scale(C<OperandId>, Tensor<ScaleEngine, ScaleLayout> const& thread_tiles, int k_tile_id, RegisterFragment& scale_regs) {
      using ScaleColumnOrder = conditional_t<OperandId == Operand::kA, SqmmaColumnOrder, BColumnOrder>;
      load_scale(ScaleColumnOrder{}, thread_tiles(_, _, _, k_tile_id), scale_regs.tensor());
    }

    template <Operand OperandId, class ScaleEngine, class ScaleLayout, class RegisterFragment, int NumScaleSlots>
    MUTLASS_DEVICE static void
    preload_scale(C<OperandId> operand_tag, Tensor<ScaleEngine, ScaleLayout> const& thread_tiles, RegisterFragment (&scale_buffer)[NumScaleSlots]) {
      if constexpr (ScaleLoadPolicy::template Mode<OperandId> == Mp32ScaleLoad::DoubleBuffered) {
        load_scale(operand_tag, thread_tiles, 0, scale_buffer[0]);
        return;
      }
      MUTLASS_PRAGMA_UNROLL
      for (int k_tile_id = 0; k_tile_id < NumScaleSlots; ++k_tile_id)
        load_scale(operand_tag, thread_tiles, k_tile_id, scale_buffer[k_tile_id]);
    }

    template <Operand OperandId, class ThreadScaleSource, int NumScaleSlots>
    MUTLASS_DEVICE static void
    preload_scale(C<OperandId> operand_tag,
                  ThreadScaleSource const& scale_source,
                  typename ThreadScaleSource::RegisterFragment (&scale_buffer)[NumScaleSlots]) {
      if constexpr (ScaleLoadPolicy::template Mode<OperandId> == Mp32ScaleLoad::PreloadAll) {
        static_assert(NumScaleSlots == ScaleLoadPolicy::StaticKTiles, "Preloading all scales requires one register fragment per K tile");
        MUTLASS_PRAGMA_UNROLL
        for (int k_tile_id = 0; k_tile_id < NumScaleSlots; ++k_tile_id) {
          load_scale<OperandId, Mp32ScaleLoad::PreloadAll>(operand_tag, scale_source, k_tile_id, scale_buffer[k_tile_id]);
          if constexpr (OperandId == Operand::kB)
            scale_buffer[k_tile_id].keep_packed();
        }
      } else {
        load_scale(operand_tag, scale_source, 0, scale_buffer[0]);
      }
    }

    template <Operand OperandId, Mp32ScaleLoad RequestedLoadMode = Mp32ScaleLoad::DoubleBuffered, class ThreadScaleSource>
    MUTLASS_DEVICE static void
    load_scale(C<OperandId>, ThreadScaleSource const& scale_source, int k_tile_id, typename ThreadScaleSource::RegisterFragment& scale_regs) {
      if constexpr (ScaleLoadPolicy::template Mode<OperandId> == RequestedLoadMode) {
        using ScaleColumnOrder = conditional_t<OperandId == Operand::kA, SqmmaColumnOrder, BColumnOrder>;
        using ScaleRecipe      = conditional_t<OperandId == Operand::kA, ScaleRecipeA, ScaleRecipeB>;
        load_scale(ScaleColumnOrder{}, Int<ScaleRecipe::ScaleGranularityMN>{},
                   scale_source.thread_tiles(_, _, _, k_tile_id), scale_regs.tensor(), scale_source.gmem_bounds);
      }
    }
  };

  template <class GmemTilesA, class GmemTilesB>
  struct TmeLoadInputs {
    GmemTilesA gmem_tiles_a;
    GmemTilesB gmem_tiles_b;
    int k_tile_count;
  };

  template <class ProblemShape>
  MUTLASS_DEVICE static auto
  load_init(ProblemShape const& problem_shape, Params const& params) {
    auto [m, n, k, num_groups] = problem_shape;
    auto gmem_a                = params.tme_load_a.get_tme_tensor(make_shape(m, k, num_groups));
    auto gmem_b                = params.tme_load_b.get_tme_tensor(make_shape(n, k, num_groups));
    auto gmem_tiles_a          = local_tile(gmem_a, TileShape{}, make_coord(_, _, _), Step<_1, Underscore, _1>{});
    auto gmem_tiles_b          = local_tile(gmem_b, TileShape{}, make_coord(_, _, _), Step<Underscore, _1, _1>{});
    return TmeLoadInputs<decltype(gmem_tiles_a), decltype(gmem_tiles_b)>{gmem_tiles_a, gmem_tiles_b, ceil_div(k, BlockK)};
  }

  MUTLASS_DEVICE static auto
  mma_init(char* smem, int mma_thread_id) {
    auto [smem_a, smem_b] = make_smem_operands(smem);
    auto thread_mma       = TiledMma{}.get_thread_slice(mma_thread_id);
    auto mma_fragment_a   = thread_mma.make_fragment_A(thread_mma.partition_A(smem_a));
    auto mma_fragment_b   = thread_mma.make_fragment_B(thread_mma.partition_B(smem_b));
    static_assert(size<2>(mma_fragment_a) == 1 && size<2>(mma_fragment_b) == 1, "MP32 SS block-scaled mainloop requires one K slice per stage");
    return make_tuple(mma_fragment_a, mma_fragment_b);
  }

  template <class ProblemShape>
  static bool
  can_implement(ProblemShape const& problem_shape, Arguments const& args) {
    if constexpr (TmeLoadPolicy::StaticKTiles > 0) {
      if (get<2>(problem_shape) != int64_t(TmeLoadPolicy::StaticKTiles) * BlockK)
        return false;
    }
    return CollectiveMma::can_implement(problem_shape, args.collective_args);
  }

  template <class ProblemShape>
  static Params
  to_underlying_arguments(ProblemShape const& problem_shape, Arguments const& args) {
    auto [m, n, k, num_groups] = problem_shape;
    auto gmem_a                = make_tensor(args.collective_args.ptr_A, make_layout(make_shape(m, k, num_groups), args.collective_args.dA));
    auto tme_load_a            = make_tme_copy<typename CollectiveMma::TmeInternalElementA>(typename CollectiveBuilder::GmemTiledCopyA{}, gmem_a,
                                                                                            take<0, 2>(typename CollectiveMma::SmemLayoutA{}),
                                                                                            select<0, 2>(TileShape{}));
    return {tme_load_a,
            make_tme_load_b(args, n, k, num_groups),
            {args.collective_args.ptr_SFA, args.scale_stride_a, m, k},
            {args.collective_args.ptr_SFB, args.scale_stride_b, n, k}};
  }

  MUTLASS_DEVICE static Pipeline
  make_pipeline() {
    typename Pipeline::Params params;
    params.transaction_bytes = CollectiveMma::TmeTransactionBytes;
    params.num_consumers     = CollectiveMma::NumTCEWarps;
    params.num_producers     = 1;
    return Pipeline(params);
  }

  template <class GmemTilesA, class GmemTilesB, class TileCoord, enable_if_t<TmeLoadPolicy::StaticKTiles == 0, GmemTilesA>* = nullptr>
  MUTLASS_DEVICE static void
  load(Params const& params,
       TmeLoadInputs<GmemTilesA, GmemTilesB> const& tme_inputs,
       TileCoord const& block_coord,
       char* smem,
       Pipeline& pipeline,
       PipelineState& producer_state) {
    if ((mutlass::canonical_warp_idx() & 3) != 0)
      return;
    auto [smem_a, smem_b] = make_smem_operands(smem);
    auto tme_copy_a       = params.tme_load_a.get_slice(0);
    auto tme_copy_b       = params.tme_load_b.get_slice(0);
    auto gmem_src_a       = tme_copy_a.partition_S(tme_inputs.gmem_tiles_a(_, _, get<0>(block_coord), _, get<3>(block_coord)));
    auto gmem_src_b       = tme_copy_b.partition_S(tme_inputs.gmem_tiles_b(_, _, get<1>(block_coord), _, get<3>(block_coord)));
    auto smem_dst_a       = tme_copy_a.partition_D(smem_a);
    auto smem_dst_b       = tme_copy_b.partition_D(smem_b);

    constexpr int KTilesPerLoadGroup = TmeLoadPolicy::KTilesPerGroup;
    int const k_tile_count           = tme_inputs.k_tile_count;
    for (int first_k_tile = 0; first_k_tile < k_tile_count; first_k_tile += KTilesPerLoadGroup) {
      MUTLASS_PRAGMA_UNROLL
      for (int k_tile_in_group = 0; k_tile_in_group < KTilesPerLoadGroup; ++k_tile_in_group, ++producer_state) {
        pipeline.producer_acquire(producer_state);
        auto tme_barrier_id = pipeline.producer_get_barrier_id(producer_state);
        copy(params.tme_load_a.with(tme_barrier_id), gmem_src_a(_, _, _, first_k_tile + k_tile_in_group),
             smem_dst_a(_, _, _, producer_state.index()));
        copy(params.tme_load_b.with(tme_barrier_id), gmem_src_b(_, _, _, first_k_tile + k_tile_in_group),
             smem_dst_b(_, _, _, producer_state.index()));
      }
    }
  }

  template <class GmemTilesA, class GmemTilesB, class TileCoord, enable_if_t<(TmeLoadPolicy::StaticKTiles > 0), GmemTilesA>* = nullptr>
  MUTLASS_DEVICE static void
  load(Params const& params,
       TmeLoadInputs<GmemTilesA, GmemTilesB> const& tme_inputs,
       TileCoord const& block_coord,
       char* smem,
       Pipeline& pipeline,
       PipelineState& producer_state) {
    int const warp_id_in_squad = mutlass::canonical_warp_idx() & 3;
    auto [smem_a, smem_b]      = make_smem_operands(smem);
    auto tme_copy_a            = params.tme_load_a.get_slice(0);
    auto tme_copy_b            = params.tme_load_b.get_slice(0);
    auto gmem_src_a            = tme_copy_a.partition_S(tme_inputs.gmem_tiles_a(_, _, get<0>(block_coord), _, get<3>(block_coord)));
    auto gmem_src_b            = tme_copy_b.partition_S(tme_inputs.gmem_tiles_b(_, _, get<1>(block_coord), _, get<3>(block_coord)));
    auto smem_dst_a            = tme_copy_a.partition_D(smem_a);
    auto smem_dst_b            = tme_copy_b.partition_D(smem_b);

    constexpr int KTilesPerLoadGroup = TmeLoadPolicy::KTilesPerGroup;
    for (int first_k_tile = 0; first_k_tile < TmeLoadPolicy::StaticKTiles; first_k_tile += KTilesPerLoadGroup) {
      MUTLASS_PRAGMA_UNROLL
      for (int k_tile_in_group = 0; k_tile_in_group < KTilesPerLoadGroup; ++k_tile_in_group, ++producer_state) {
        if (warp_id_in_squad != 0)
          continue;
        pipeline.producer_acquire(producer_state);
        auto tme_barrier_id = pipeline.producer_get_barrier_id(producer_state);
        copy(params.tme_load_a.with(tme_barrier_id), gmem_src_a(_, _, _, first_k_tile + k_tile_in_group),
             smem_dst_a(_, _, _, producer_state.index()));
        copy(params.tme_load_b.with(tme_barrier_id), gmem_src_b(_, _, _, first_k_tile + k_tile_in_group),
             smem_dst_b(_, _, _, producer_state.index()));
      }
    }
  }

  template <class MmaOperands, class ScaleFragmentA, class ScaleFragmentB, class Accumulator>
  MUTLASS_DEVICE static void
  mma(MmaOperands const& mma_operands,
      ScaleFragmentA const& scale_fragment_a,
      ScaleFragmentB const& scale_fragment_b,
      Accumulator& accum,
      Pipeline& pipeline,
      PipelineState& consumer_state) {
    static_assert(is_rmem<Accumulator>::value, "The SQMMA accumulator fragment must reside in registers");
    pipeline.consumer_wait(consumer_state);
    int stage_id = consumer_state.index();
    mute::gemm(TiledMma{}, make_zip_tensor(get<0>(mma_operands)(_, _, _, stage_id), scale_fragment_a.tensor()),
               make_zip_tensor(get<1>(mma_operands)(_, _, _, stage_id), scale_fragment_b.tensor()), accum);
    warpsquad_commit_batch();
    warpsquad_wait();
    pipeline.consumer_release(consumer_state);
    ++consumer_state;
  }

  template <bool DoubleBufferScales = false, class MmaOperands, class ScaleFragmentA, class ScaleFragmentB, class Accumulator, int NumScaleSlots>
  MUTLASS_DEVICE static void
  mma(MmaOperands const& mma_operands,
      ScaleFragmentA (&scale_buffer_a)[NumScaleSlots],
      ScaleFragmentB (&scale_buffer_b)[NumScaleSlots],
      int k_tile_id,
      Accumulator& accum,
      Pipeline& pipeline,
      PipelineState& consumer_state,
      PipelineState& release_state) {
    static_assert(is_rmem<Accumulator>::value, "The SQMMA accumulator fragment must reside in registers");
    pipeline.consumer_wait(consumer_state);
    TiledMma tiled_mma;
    tiled_mma.accumulate_ = k_tile_id == 0 ? MP31::SQMMA::ScaleOut::Zero : MP31::SQMMA::ScaleOut::One;
    if (k_tile_id == 0) {
      // Keep both packed scale operands live across the first SQMMA with zero C input.
      MUTLASS_PRAGMA_UNROLL
      for (auto& scale_word : scale_buffer_a[0].packed_scale_words)
        asm volatile("" : "+R"(scale_word));
      MUTLASS_PRAGMA_UNROLL
      for (auto& scale_word : scale_buffer_b[0].packed_scale_words)
        asm volatile("" : "+R"(scale_word));
    }
    int scale_slot = k_tile_id;
    if constexpr (DoubleBufferScales)
      scale_slot = k_tile_id % NumScaleSlots;
    int const stage_id  = consumer_state.index();
    auto const& scale_a = scale_buffer_a[scale_slot];
    auto const& scale_b = scale_buffer_b[scale_slot];
    mute::gemm(tiled_mma, make_zip_tensor(get<0>(mma_operands)(_, _, _, stage_id), scale_a.tensor()),
               make_zip_tensor(get<1>(mma_operands)(_, _, _, stage_id), scale_b.tensor()), accum);
    warpsquad_commit_batch();
    if (k_tile_id == 0) {
      MUTLASS_PRAGMA_UNROLL
      for (auto const& scale_word : scale_buffer_a[0].packed_scale_words)
        asm volatile("" ::"R"(scale_word) : "memory");
      MUTLASS_PRAGMA_UNROLL
      for (auto const& scale_word : scale_buffer_b[0].packed_scale_words)
        asm volatile("" ::"R"(scale_word) : "memory");
    }
    ++consumer_state;
    warpsquad_wait();
    pipeline.consumer_release(release_state);
    ++release_state;
  }
};

template <Mp32BlockScaledStore OutputStoreMode,
          GemmType GemmMode,
          class EpiloguePolicy,
          class ElementD,
          class StrideD,
          class TileShape,
          class TiledMma,
          class StaticProblemShape = Shape<_0, _0, _0>>
class Mp32BlockScaledEpilogue {
  static constexpr int StaticProblemM       = size<0>(StaticProblemShape{});
  static constexpr int StaticProblemN       = size<1>(StaticProblemShape{});
  static constexpr bool QuantizeOutput      = detail::is_epilogue_quantize_v<EpiloguePolicy>;
  static constexpr bool IsMaskedGroupedGemm = GemmMode == GemmType::MGroupedMasked;
  static constexpr bool IndexOutputByGroup  = IsMaskedGroupedGemm || GemmMode == GemmType::Batched;
  static constexpr int BlockM               = size<0>(TileShape{});
  static constexpr int BlockN               = size<1>(TileShape{});

 public:
  static constexpr bool UsesTme = OutputStoreMode == Mp32BlockScaledStore::Tme;

 private:
  static_assert(!UsesTme || GemmMode == GemmType::Normal || GemmMode == GemmType::Batched, "TME output requires normal or batched GEMM");
  static_assert((OutputStoreMode != Mp32BlockScaledStore::LsuBf16x8 && OutputStoreMode != Mp32BlockScaledStore::PermuteN) ||
                    (!QuantizeOutput && GemmMode == GemmType::Normal && mutlass::gemm::detail::is_major<1, StrideD>()),
                "Packed LSU stores require unquantized row-major output from a normal GEMM");
  static_assert(OutputStoreMode != Mp32BlockScaledStore::PermuteN || is_same_v<ElementD, mutlass::bfloat16_t>,
                "PermuteN packs pairs of BF16 output elements");
  static_assert(OutputStoreMode != Mp32BlockScaledStore::LsuBf16x8 || (StaticProblemN > 0 && StaticProblemN % 32 == 0),
                "LsuBf16x8 requires a positive problem N divisible by 32");
  static_assert(OutputStoreMode != Mp32BlockScaledStore::PermuteN || (StaticProblemN > 0 && StaticProblemN % 128 == 0),
                "PermuteN requires a positive problem N divisible by 128");

  using TmeOutputOp     = mutlass::epilogue::thread::LinearCombination<ElementD, 4, float, float>;
  using EpilogueBackend = conditional_t<QuantizeOutput, detail::Mp32QuantEpilogue<EpiloguePolicy, TileShape, TiledMma, UsesTme>,
                                        conditional_t<UsesTme, detail::Mp32TmeEpilogue<StrideD, TmeOutputOp, TileShape, TiledMma>,
                                                      detail::Mp32NoTmeEpilogue>>;
  struct DirectParams {
    ElementD* output_ptr;
    StrideD output_stride;
  };

 public:
  using Params                     = conditional_t<QuantizeOutput || UsesTme, typename EpilogueBackend::Params, DirectParams>;
  using SharedStorage              = typename EpilogueBackend::SharedStorage;
  static constexpr int NumBarriers = EpilogueBackend::NumBarriers;

 private:
  Params const& params_;
  int barrier_base_;

  MUTLASS_DEVICE static int
  valid_rows(int m, int group_id, int32_t const* grouped_layout) {
    if constexpr (IsMaskedGroupedGemm)
      return min(m, max(0, int(__ldg(grouped_layout + group_id))));
    return m;
  }

  template <class ProblemShape, class TileCoord>
  MUTLASS_DEVICE auto
  partition_direct_output(ProblemShape const& problem_shape, TileCoord const& block_coord, int n, int mma_thread_id, int32_t const* grouped_layout)
      const {
    int m                  = StaticProblemM > 0 ? StaticProblemM : get<0>(problem_shape);
    int group_id           = IndexOutputByGroup ? get<3>(block_coord) : 0;
    auto output_tile_shape = take<0, 2>(TileShape{});
    auto thread_mma        = TiledMma{}.get_thread_slice(mma_thread_id);
    auto gmem_output       = make_tensor(make_gmem_ptr(params_.output_ptr),
                                         make_shape(m, n, IndexOutputByGroup ? get<3>(problem_shape) : 1), params_.output_stride);
    auto thread_output = thread_mma.partition_C(local_tile(gmem_output, output_tile_shape,
                                                           make_coord(get<0>(block_coord), get<1>(block_coord), group_id)));
    auto coords_in_tile = thread_mma.partition_C(make_identity_tensor(output_tile_shape));
    auto remaining_mn   = make_coord(valid_rows(m, group_id, grouped_layout) - get<0>(block_coord) * BlockM, n - get<1>(block_coord) * BlockN);
    return make_tuple(thread_output, coords_in_tile, remaining_mn);
  }

  template <class CoordInTile, class RemainingMN>
  MUTLASS_DEVICE static bool
  packed_store_in_bounds(CoordInTile const& coord_in_tile, RemainingMN const& remaining_mn) {
    constexpr bool AllMTilesInBounds = StaticProblemM > 0 && StaticProblemM % BlockM == 0;
    constexpr bool AllNTilesInBounds = StaticProblemN > 0 && StaticProblemN % BlockN == 0;
    return (AllMTilesInBounds || get<0>(coord_in_tile) < get<0>(remaining_mn)) && (AllNTilesInBounds || get<1>(coord_in_tile) < get<1>(remaining_mn));
  }

 public:
  template <class ProblemShape>
  static bool
  can_implement(ProblemShape const& problem_shape, ElementD* output_ptr, StrideD const& output_stride) {
    if (StaticProblemM > 0 && get<0>(problem_shape) != StaticProblemM)
      return false;
    if constexpr (UsesTme && !QuantizeOutput) {
      return EpilogueBackend::can_implement(problem_shape, {{1.0f, 0.0f}, nullptr, output_stride, output_ptr, output_stride});
    } else if constexpr (OutputStoreMode == Mp32BlockScaledStore::PermuteN) {
      return get<1>(problem_shape) == StaticProblemN && reinterpret_cast<uintptr_t>(output_ptr) % 4 == 0 && get<0>(output_stride) % 2 == 0;
    } else if constexpr (OutputStoreMode == Mp32BlockScaledStore::LsuBf16x8) {
      return get<1>(problem_shape) == StaticProblemN;
    }
    return true;
  }

  template <class ProblemShape>
  static Params
  to_underlying_arguments(ProblemShape const& problem_shape,
                          ElementD* output_ptr,
                          StrideD const& output_stride,
                          detail::QuantizedOutputArguments const& quant_output) {
    if constexpr (QuantizeOutput) {
      return EpilogueBackend::to_underlying_arguments(problem_shape, output_ptr, output_stride, quant_output);
    } else if constexpr (UsesTme) {
      return EpilogueBackend::to_underlying_arguments(problem_shape, {{1.0f, 0.0f}, nullptr, output_stride, output_ptr, output_stride}, nullptr);
    } else {
      return {output_ptr, output_stride};
    }
  }

  MUTLASS_DEVICE static void
  initialize(int cta_thread_id, int barrier_base) {
    if constexpr (UsesTme)
      EpilogueBackend::initialize(cta_thread_id, barrier_base);
  }

  MUTLASS_DEVICE
  Mp32BlockScaledEpilogue(Params const& params, int barrier_base) : params_(params), barrier_base_(barrier_base) {
  }

 private:
  template <class ProblemShape, class TileCoord, class Accumulator>
  MUTLASS_DEVICE void
  store(C<Mp32BlockScaledStore::RegisterToGlobalElementwise>,
        ProblemShape const& problem_shape,
        TileCoord const& block_coord,
        Accumulator const& accum,
        int mma_thread_id,
        int32_t const* grouped_layout,
        char*) const {
    auto output_partition      = partition_direct_output(problem_shape, block_coord, get<1>(problem_shape), mma_thread_id, grouped_layout);
    auto& thread_output        = get<0>(output_partition);
    auto const& coords_in_tile = get<1>(output_partition);
    auto const& remaining_mn   = get<2>(output_partition);
    MUTE_STATIC_ASSERT_V(size(thread_output) == size(accum));

    auto store_fragment = [&](auto is_in_bounds) {
      MUTLASS_PRAGMA_UNROLL
      for (int fragment_index = 0; fragment_index < size(accum); ++fragment_index) {
        if (is_in_bounds(fragment_index))
          thread_output(fragment_index) = ElementD(accum(fragment_index));
      }
    };
    if (get<0>(remaining_mn) >= BlockM && get<1>(remaining_mn) >= BlockN) {
      store_fragment([](int) { return true; });
    } else {
      store_fragment([&](int fragment_index) { return elem_less(coords_in_tile(fragment_index), remaining_mn); });
    }
  }

  template <class ProblemShape, class TileCoord, class Accumulator>
  MUTLASS_DEVICE void
  store(C<Mp32BlockScaledStore::LsuBf16x8>,
        ProblemShape const& problem_shape,
        TileCoord const& block_coord,
        Accumulator const& accum,
        int mma_thread_id,
        int32_t const* grouped_layout,
        char*) const {
    auto [thread_output, coords_in_tile, remaining_mn] = partition_direct_output(problem_shape, block_coord, StaticProblemN,
                                                                                 mma_thread_id, grouped_layout);
    MUTE_STATIC_ASSERT_V(size(thread_output) == size(accum));
    // The eight values of each lane cover one 32-column group in the SQMMA C layout.
    static_assert(size<1>(typename TiledMma::AtomShape_MNK{}) % 32 == 0 && decltype(size(accum))::value % 8 == 0,
                  "LsuBf16x8 stores eight values per lane for each group of 32 SQMMA columns");
    MUTLASS_PRAGMA_UNROLL
    for (int pack_begin = 0; pack_begin < size(accum); pack_begin += 8) {
      if (packed_store_in_bounds(coords_in_tile(pack_begin), remaining_mn)) {
        MUTLASS_PRAGMA_UNROLL
        for (int value_in_pack = 0; value_in_pack < 8; ++value_in_pack) {
          thread_output(pack_begin + value_in_pack) = ElementD(accum(pack_begin + value_in_pack));
        }
      }
    }
  }

  template <class ProblemShape, class TileCoord, class Accumulator>
  MUTLASS_DEVICE void
  store(C<Mp32BlockScaledStore::PermuteN>,
        ProblemShape const& problem_shape,
        TileCoord const& block_coord,
        Accumulator const& accum,
        int mma_thread_id,
        int32_t const* grouped_layout,
        char*) const {
    auto [thread_output, coords_in_tile, remaining_mn] = partition_direct_output(problem_shape, block_coord, StaticProblemN,
                                                                                 mma_thread_id, grouped_layout);
    MUTE_STATIC_ASSERT_V(size(thread_output) == size(accum));
    static_assert(size<1>(typename TiledMma::AtomShape_MNK{}) % 128 == 0 && decltype(size(accum))::value % 32 == 0,
                  "PermuteN packs 32 BF16 values per lane across 128 SQMMA columns");
    MUTLASS_PRAGMA_UNROLL
    for (int pack_begin = 0; pack_begin < size(accum); pack_begin += 32) {
      if (packed_store_in_bounds(coords_in_tile(pack_begin), remaining_mn)) {
        arch::PackedBf16Registers16 packed_bf16_pairs;
        MUTLASS_PRAGMA_UNROLL
        for (int pair_id = 0; pair_id < 16; ++pair_id) {
          mutlass::Array<float, 2> float_pair;
          float_pair[0]              = accum(pack_begin + 2 * pair_id);
          float_pair[1]              = accum(pack_begin + 2 * pair_id + 1);
          auto bf16_pair             = mutlass::NumericArrayConverter<mutlass::bfloat16_t, float, 2>{}(float_pair);
          packed_bf16_pairs[pair_id] = __builtin_bit_cast(int, bf16_pair);
        }
        arch::store(&thread_output(pack_begin), packed_bf16_pairs);
      }
    }
  }

  template <class ProblemShape, class TileCoord, class Accumulator>
  MUTLASS_DEVICE void
  store(C<Mp32BlockScaledStore::Tme>,
        ProblemShape const& problem_shape,
        TileCoord const& block_coord,
        Accumulator const& accum,
        int mma_thread_id,
        int32_t const*,
        char* shared_storage) const {
    EpilogueBackend(params_, barrier_base_)(problem_shape, TileShape{}, block_coord, accum, TiledMma{},
                                            make_tuple(_0{}, _0{}, _0{}), mma_thread_id, shared_storage);
  }

  template <class ProblemShape, class TileCoord, class Accumulator>
  MUTLASS_DEVICE void
  store(C<EpilogueType::Quantize>,
        ProblemShape const& problem_shape,
        TileCoord const& block_coord,
        Accumulator const& accum,
        int mma_thread_id,
        int32_t const* grouped_layout,
        char* shared_storage) const {
    int group_id        = IndexOutputByGroup ? get<3>(block_coord) : 0;
    auto thread_mma     = TiledMma{}.get_thread_slice(mma_thread_id);
    auto coords_in_tile = thread_mma.partition_C(make_identity_tensor(take<0, 2>(TileShape{})));
    EpilogueBackend(params_, barrier_base_)
        .store(accum, coords_in_tile, mma_thread_id, get<0>(block_coord) * BlockM, get<1>(block_coord) * BlockN, group_id,
               valid_rows(get<0>(problem_shape), group_id, grouped_layout), get<1>(problem_shape), shared_storage);
  }

 public:
  template <class ProblemShape, class TileCoord, class Accumulator>
  MUTLASS_DEVICE void
  store(ProblemShape const& problem_shape,
        TileCoord const& block_coord,
        Accumulator const& accum,
        int mma_thread_id,
        int32_t const* grouped_layout,
        char* shared_storage) const {
    using StoreTag = conditional_t<QuantizeOutput, C<EpilogueType::Quantize>, C<OutputStoreMode>>;
    store(StoreTag{}, problem_shape, block_coord, accum, mma_thread_id, grouped_layout, shared_storage);
  }

  MUTLASS_DEVICE void
  tail(int mma_thread_id) const {
    if constexpr (UsesTme)
      EpilogueBackend(params_, barrier_base_).tail(mma_thread_id);
  }
};

}  // namespace collective

// Block-scaled SS GEMM supports single matrices and batches. Contiguous groups
// flatten A/D over M. Masked groups specify a valid row count for each group.
template <GemmType GemmMode,
          typename OperandFormatA,
          typename OperandFormatB,
          typename ElementD,
          typename StrideA,
          typename StrideB,
          typename StrideD,
          typename TileShape,
          uint32_t PipelineStages,
          int RequestedInstructionM = 0,
          int RequestedInstructionN = 0,
          Mp32BlockScaledStore OutputStoreMode = Mp32BlockScaledStore::RegisterToGlobalElementwise,
          typename EpiloguePolicy = EpilogueGemm,
          typename ScaleRecipeA = detail::InputScaleRecipe<1, 32>,
          typename ScaleRecipeB = detail::InputScaleRecipe<1, 32>,
          typename TileSchedulerTag = void,
          int StaticProblemN = 0,
          typename ScaleLoadPolicy = Mp32DoubleBufferedScales<>,
          TME::CacheHint TmeBOuterCacheHint = TME::CacheHint::CACHE_NORMAL,
          int StaticProblemM = 0,
          typename TmeLoadPolicy = Mp32TmeLoadKUnroll<>,
          int StaticProblemK = 0,
          bool RetireIdleTmeWarps = false>
struct Mp32BlockScaledKernel {
  static constexpr bool HasCustomTileSchedule = !is_void_v<TileSchedulerTag>;
  static constexpr bool IsDirectGrid = is_same_v<TileSchedulerTag, Mp32BlockScaledDirectN> || is_same_v<TileSchedulerTag, Mp32BlockScaledDirectMN>;
  static_assert(!HasCustomTileSchedule || GemmMode == GemmType::Normal, "Calibrated tile schedules require normal GEMM");
  static_assert(GemmMode == GemmType::Normal || GemmMode == GemmType::Batched || GemmMode == GemmType::MGroupedContiguous ||
                    GemmMode == GemmType::MGroupedMasked,
                "MP32 block-scaled GEMM supports normal, batched, contiguous and masked modes");
  static constexpr bool IsMaskedGroupedGemm = GemmMode == GemmType::MGroupedMasked;

  static constexpr int BlockM = size<0>(TileShape{});
  static constexpr int BlockN = size<1>(TileShape{});

  using Operand                              = mutlass::gemm::Operand;
  using OperandATag                          = C<Operand::kA>;
  using OperandBTag                          = C<Operand::kB>;
  static constexpr int ScalePolicyKTileCount = ScaleLoadPolicy::StaticKTiles;
  static constexpr bool PreloadAllScalesA    = ScaleLoadPolicy::template Mode<Operand::kA> == Mp32ScaleLoad::PreloadAll;
  static constexpr bool PreloadAllScalesB    = ScaleLoadPolicy::template Mode<Operand::kB> == Mp32ScaleLoad::PreloadAll;
  static constexpr bool StreamPackedScales   = (ScaleLoadPolicy::template Mode<Operand::kA> == Mp32ScaleLoad::DoubleBuffered) &&
                                               (ScaleLoadPolicy::template Mode<Operand::kB> == Mp32ScaleLoad::DoubleBuffered) &&
                                               (OutputStoreMode == Mp32BlockScaledStore::PermuteN) &&
                                               StaticProblemK > 0 && ScalePolicyKTileCount > 0;
  static constexpr bool UsePackedScaleMainloop = ((PreloadAllScalesA && PreloadAllScalesB) || StreamPackedScales) && StaticProblemN > 0 &&
                                                 StaticProblemN % BlockN == 0 && StaticProblemK > 0 &&
                                                 StaticProblemK == ScalePolicyKTileCount * size<2>(TileShape{});

  // A zero extent is supplied at runtime. The epilogue also supports a fixed N alone.
  using StaticProblemShape      = Shape<Int<StaticProblemM>, Int<StaticProblemN>, Int<StaticProblemK>>;
  using StaticScaleProblemShape = conditional_t<StaticProblemK == 0, void, StaticProblemShape>;
  using Mainloop                = collective::Mp32BlockScaledMainloop<OperandFormatA, OperandFormatB, StrideA, StrideB, TileShape, PipelineStages,
                                                                      RequestedInstructionM, RequestedInstructionN, OutputStoreMode,
                                                                      ScaleRecipeA, ScaleRecipeB, TmeBOuterCacheHint, TmeLoadPolicy>;
  using ScaleLoader = typename Mainloop::template Mp32BlockScaledLoadScale<ScaleLoadPolicy, StaticScaleProblemShape>;
  using Epilogue    = collective::Mp32BlockScaledEpilogue<OutputStoreMode, GemmMode, EpiloguePolicy, ElementD, StrideD,
                                                          TileShape, typename Mainloop::TiledMmaForLogicalN, StaticProblemShape>;

  static constexpr int NumThreadsPerWarpSquad          = mutlass::NumThreadsPerWarpSquad;
  static constexpr int NumLoadWarpSquads               = 1;
  static constexpr int NumMmaWarpSquads                = Mainloop::NumMmaWarpSquads;
  static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
  static constexpr uint32_t MaxThreadsPerBlock         = (NumLoadWarpSquads + NumMmaWarpSquads) * NumThreadsPerWarpSquad;
  static constexpr int SmemAlignmentBytes              = mute::max(Mainloop::SmemAlignmentBytes, int(alignof(typename Epilogue::SharedStorage)));
  using SharedStorage                                  = typename Mainloop::SharedStorage;

  static constexpr int EpilogueSmemAlignmentBytes = alignof(typename Epilogue::SharedStorage);
  static constexpr int EpilogueSmemOffsetBytes = Epilogue::UsesTme
                                                 ? mute::ceil_div(int(sizeof(SharedStorage)), EpilogueSmemAlignmentBytes) * EpilogueSmemAlignmentBytes
                                                 : 0;
  static constexpr int SharedStorageSize = Epilogue::UsesTme
                                           ? EpilogueSmemOffsetBytes + int(sizeof(typename Epilogue::SharedStorage))
                                           : int(sizeof(SharedStorage));
  static constexpr int EpilogueBarrierBase = Mainloop::NumBarriers;
  static constexpr int NumBarriers         = EpilogueBarrierBase + Epilogue::NumBarriers;

  using Scheduler = conditional_t<GemmMode != GemmType::Normal,
                                  detail::Mp31PersistentTileScheduler<GemmMode, BlockM, BlockN, IsMaskedGroupedGemm ? 4 : 2>,
                                  conditional_t<HasCustomTileSchedule,
                                                detail::Mp32BlockScaledTileSchedule<BlockM, BlockN, TileSchedulerTag, StaticProblemShape>,
                                                mutlass::gemm::kernel::detail::PersistentTileScheduler>>;

  static_assert(TmeLoadPolicy::StaticKTiles == 0 || ScaleLoadPolicy::StaticKTiles == 0 ||
                    TmeLoadPolicy::StaticKTiles == ScaleLoadPolicy::StaticKTiles,
                "TME and scale load policies must agree on the K tile count");
  static_assert(StaticProblemK == 0 || (StaticProblemM > 0 && StaticProblemN > 0 && StaticProblemK > 0 && GemmMode == GemmType::Normal &&
                                        ScaleRecipeA::IsPerRowK32 && ScaleRecipeB::IsPerRowK32),
                "A fixed K requires a full normal GEMM shape and per-row K32 scales");
  static_assert(MaxThreadsPerBlock <= 1024, "An MP32 CTA supports at most 1024 threads");
  static_assert(SharedStorageSize <= 256 * 1024, "An MP32 CTA supports at most 256 KiB of shared memory");
  static_assert(NumBarriers + mutlass::arch::AsyncBarrier::ReservedAsyncBarrierCount <=
                    mutlass::arch::AsyncBarrier::HardwareMaxNumAsyncTransactionBarriers,
                "Mainloop, epilogue, and reserved barriers must fit the MP32 hardware limit");

  struct Arguments {
    typename OperandFormatA::DataType const* ptr_a              = nullptr;
    typename OperandFormatB::DataType const* ptr_b              = nullptr;
    ElementD* ptr_d                                             = nullptr;
    typename OperandFormatA::ScaleFactorType const* ptr_scale_a = nullptr;
    typename OperandFormatB::ScaleFactorType const* ptr_scale_b = nullptr;

    detail::InputScaleStride sf_stride_a{}, sf_stride_b{};

    int32_t const* ptr_grouped_layout = nullptr;

    StrideA stride_a{};
    StrideB stride_b{};
    StrideD stride_d{};

    int m          = 0;
    int n          = 0;
    int k          = 0;
    int num_groups = 0;
    int expected_m = 0;
    int num_mps    = 0;

    detail::QuantizedOutputArguments quant_output{};
  };

  static auto
  get_scheduler_params(Arguments const& args) {
    if constexpr (GemmMode == GemmType::Normal) {
      return Scheduler::to_underlying_arguments(make_shape(args.m, args.n, args.k, args.num_groups), TileShape{},
                                                mutlass::KernelHardwareInfo{}, typename Scheduler::Arguments{});
    } else {
      return Int<0>{};
    }
  }

  struct Params {
    using SchedulerParams = decltype(get_scheduler_params(declval<Arguments const&>()));

    typename Mainloop::Params mainloop;
    int32_t const* ptr_grouped_layout;

    int m, n, k;
    int num_groups;
    int expected_m;
    int num_mps;

    typename Epilogue::Params epilogue;
    SchedulerParams scheduler;

    MUTLASS_DEVICE Scheduler
    make_scheduler() const {
      if constexpr (GemmMode == GemmType::Normal) {
        return Scheduler(scheduler);
      } else {
        return Scheduler(m, n, num_groups, ptr_grouped_layout, expected_m);
      }
    }
  };

  static typename Mainloop::Arguments
  get_mainloop_arguments(Arguments const& args) {
    return {{args.ptr_a, args.stride_a, args.ptr_b, args.stride_b, args.ptr_scale_a, args.ptr_scale_b}, args.sf_stride_a, args.sf_stride_b};
  }

  static bool
  can_implement(Arguments const& args) {
    if constexpr (StaticProblemK > 0) {
      if (args.m != StaticProblemM || args.n != StaticProblemN || args.k != StaticProblemK || args.num_groups != 1 ||
          reinterpret_cast<uintptr_t>(args.ptr_scale_a) % 4 != 0 || reinterpret_cast<uintptr_t>(args.ptr_scale_b) % 4 != 0 ||
          args.sf_stride_a.mn != 1 || args.sf_stride_a.k != args.m || args.sf_stride_b.mn != 1 || args.sf_stride_b.k != args.n)
        return false;
    }
    if constexpr (ScaleLoadPolicy::StaticKTiles > 0) {
      if (args.k != int64_t(ScaleLoadPolicy::StaticKTiles) * size<2>(TileShape{}))
        return false;
    }
    if constexpr (HasCustomTileSchedule) {
      if (!Scheduler::can_implement(args.m, args.n))
        return false;
    }
    auto problem_shape = make_shape(args.m, args.n, args.k, args.num_groups);
    return Mainloop::can_implement(problem_shape, get_mainloop_arguments(args)) &&
           Epilogue::can_implement(make_shape(args.m, args.n, args.k, 1), args.ptr_d, args.stride_d);
  }

  static Params
  to_underlying_arguments(Arguments const& args) {
    auto problem_shape = make_shape(args.m, args.n, args.k, args.num_groups);
    return {Mainloop::to_underlying_arguments(problem_shape, get_mainloop_arguments(args)),
            args.ptr_grouped_layout,
            args.m,
            args.n,
            args.k,
            args.num_groups,
            args.expected_m,
            args.num_mps,
            Epilogue::to_underlying_arguments(problem_shape, args.ptr_d, args.stride_d, args.quant_output),
            get_scheduler_params(args)};
  }

  static dim3
  get_grid_shape(Params const& params) {
    if constexpr (IsDirectGrid) {
      return Scheduler::get_grid_shape(params.scheduler);
    }
    int const num_ctas = params.num_mps > 0 ? params.num_mps : 1;
    return dim3(uint32_t(num_ctas), 1u, 1u);
  }

  template <class WorkTileInfo>
  MUTLASS_DEVICE static bool
  work_is_compute_valid(WorkTileInfo const& work_tile) {
    if constexpr (GemmMode == GemmType::Normal) {
      return work_tile.is_valid();
    } else {
      return work_tile.is_compute_valid();
    }
  }

  template <class WorkTileInfo>
  MUTLASS_DEVICE static auto
  get_block_coord(WorkTileInfo const& work_tile) {
    if constexpr (GemmMode == GemmType::Normal) {
      return make_coord(int(work_tile.M_idx), int(work_tile.N_idx), _, 0);
    } else {
      return make_coord(int(work_tile.m_row_offset) / BlockM, int(work_tile.N_idx), _, int(work_tile.G_idx));
    }
  }

  template <class ScaleSourceA, class ScaleSourceB, class MmaOperands, class Accumulator, enable_if_t<UsePackedScaleMainloop, Accumulator>* = nullptr>
  MUTLASS_DEVICE static void
  consume_k_tiles(tuple<ScaleSourceA, ScaleSourceB> const& scale_sources,
                  int /*k_tile_count*/,
                  MmaOperands const& mma_operands,
                  Accumulator& accum,
                  typename Mainloop::Pipeline& pipeline,
                  typename Mainloop::PipelineState& consumer_state) {
    auto const& [scale_source_a, scale_source_b] = scale_sources;
    // A partial M tile carries its bounds. All B columns and K tiles are complete here.
    auto const& scale_load_input_a = conditional_return<(StaticProblemM % BlockM == 0)>(scale_source_a.thread_tiles, scale_source_a);
    constexpr int NumScaleSlots    = StreamPackedScales ? 2 : ScalePolicyKTileCount;
    typename ScaleSourceA::RegisterFragment scale_buffer_a[NumScaleSlots];
    typename ScaleSourceB::RegisterFragment scale_buffer_b[NumScaleSlots];
    ScaleLoader::preload_scale(OperandATag{}, scale_load_input_a, scale_buffer_a);
    ScaleLoader::preload_scale(OperandBTag{}, scale_source_b.thread_tiles, scale_buffer_b);

    auto release_state = consumer_state;
    MUTLASS_PRAGMA_UNROLL
    for (int k_tile_id = 0; k_tile_id < ScalePolicyKTileCount; ++k_tile_id) {
      if constexpr (StreamPackedScales) {
        if (k_tile_id + 1 < ScalePolicyKTileCount) {
          int const next_scale_slot = (k_tile_id + 1) % NumScaleSlots;
          ScaleLoader::load_scale(OperandATag{}, scale_load_input_a, k_tile_id + 1, scale_buffer_a[next_scale_slot]);
          ScaleLoader::load_scale(OperandBTag{}, scale_source_b.thread_tiles, k_tile_id + 1, scale_buffer_b[next_scale_slot]);
        }
      }
      Mainloop::template mma<StreamPackedScales>(mma_operands, scale_buffer_a, scale_buffer_b, k_tile_id,
                                                 accum, pipeline, consumer_state, release_state);
    }
  }

  template <class ScaleSourceA,
            class ScaleSourceB,
            class MmaOperands,
            class Accumulator,
            enable_if_t<!UsePackedScaleMainloop, Accumulator>* = nullptr>
  MUTLASS_DEVICE static void
  consume_k_tiles(tuple<ScaleSourceA, ScaleSourceB> const& scale_sources,
                  int k_tile_count,
                  MmaOperands const& mma_operands,
                  Accumulator& accum,
                  typename Mainloop::Pipeline& pipeline,
                  typename Mainloop::PipelineState& consumer_state) {
    auto const& [scale_source_a, scale_source_b] = scale_sources;
    typename ScaleSourceA::RegisterFragment scale_buffer_a[PreloadAllScalesA ? ScalePolicyKTileCount : 2];
    typename ScaleSourceB::RegisterFragment scale_buffer_b[PreloadAllScalesB ? ScalePolicyKTileCount : 2];
    constexpr int StaticKTileCount = ScalePolicyKTileCount ? ScalePolicyKTileCount : TmeLoadPolicy::StaticKTiles;
    int const total_k_tiles        = StaticKTileCount ? StaticKTileCount : k_tile_count;

    ScaleLoader::preload_scale(OperandATag{}, scale_source_a, scale_buffer_a);
    // Keep all SFA loads ahead of SFB loads when both operands preload K.
    if constexpr (PreloadAllScalesA && PreloadAllScalesB)
      asm volatile("" ::: "memory");
    ScaleLoader::preload_scale(OperandBTag{}, scale_source_b, scale_buffer_b);
    int k_tile_id = 0;
    // Unroll static K pairs so preloaded fragments stay indexed by constants.
#pragma unroll(ScalePolicyKTileCount > 1 ? ScalePolicyKTileCount / 2 : 1)
    for (; k_tile_id + 1 < total_k_tiles; k_tile_id += 2) {
      int const first_scale_slot_a = PreloadAllScalesA ? k_tile_id : 0;
      int const first_scale_slot_b = PreloadAllScalesB ? k_tile_id : 0;
      ScaleLoader::load_scale(OperandATag{}, scale_source_a, k_tile_id + 1, scale_buffer_a[1]);
      ScaleLoader::load_scale(OperandBTag{}, scale_source_b, k_tile_id + 1, scale_buffer_b[1]);
      Mainloop::mma(mma_operands, scale_buffer_a[first_scale_slot_a], scale_buffer_b[first_scale_slot_b], accum, pipeline, consumer_state);
      if (k_tile_id + 2 < total_k_tiles) {
        ScaleLoader::load_scale(OperandATag{}, scale_source_a, k_tile_id + 2, scale_buffer_a[0]);
        ScaleLoader::load_scale(OperandBTag{}, scale_source_b, k_tile_id + 2, scale_buffer_b[0]);
      }
      Mainloop::mma(mma_operands, scale_buffer_a[first_scale_slot_a + 1], scale_buffer_b[first_scale_slot_b + 1], accum, pipeline, consumer_state);
    }
    if (k_tile_id < total_k_tiles) {
      Mainloop::mma(mma_operands, scale_buffer_a[PreloadAllScalesA ? k_tile_id : 0],
                    scale_buffer_b[PreloadAllScalesB ? k_tile_id : 0], accum, pipeline, consumer_state);
    }
  }

  MUTLASS_DEVICE void
  operator()(Params const& params, char* smem) {
    mutlass::arch::allocate_async_barriers(NumBarriers);
    auto pipeline       = Mainloop::make_pipeline();
    auto producer_state = mutlass::make_producer_start_state<typename Mainloop::Pipeline>();
    typename Mainloop::PipelineState consumer_state;
    auto problem_shape = [&] {
      if constexpr (StaticProblemK == 0) {
        return make_shape(params.m, params.n, params.k, params.num_groups);
      } else {
        return append(StaticProblemShape{}, _1{});
      }
    }();
    auto tme_inputs                         = Mainloop::load_init(problem_shape, params.mainloop);
    auto scheduler                          = params.make_scheduler();
    constexpr bool ProducerSquadIsLast      = StreamPackedScales;
    int const first_thread_after_mma_squads = NumMmaWarpSquads * NumThreadsPerWarpSquad;
    bool is_producer_squad                  = ProducerSquadIsLast
                                              ? int(threadIdx.x) >= first_thread_after_mma_squads
                                              : mutlass::canonical_warp_squad_idx() < NumLoadWarpSquads;
    int mma_thread_id = ProducerSquadIsLast ? int(threadIdx.x) : int(threadIdx.x) - NumLoadWarpSquads * NumThreadsPerWarpSquad;
    Epilogue::initialize(int(threadIdx.x), EpilogueBarrierBase);
    __syncthreads();
    // Register stores need only the elected TME warp after CTA initialization.
    if constexpr (RetireIdleTmeWarps && !Epilogue::UsesTme) {
      if (is_producer_squad && (mutlass::canonical_warp_idx() & 3) != 0)
        return;
    }

    // Producer
    if (is_producer_squad) {
      auto work_tile = scheduler.initial_work_tile_info();
      MUTLASS_PRAGMA_NO_UNROLL
      while (work_tile.is_valid()) {
        if constexpr (StaticProblemK == 0 || IsDirectGrid || !HasCustomTileSchedule)
          __musa_loop_transparent_outermost();

        // Padding-only tiles produce no pipeline transactions.
        if (work_is_compute_valid(work_tile)) {
          Mainloop::load(params.mainloop, tme_inputs, get_block_coord(work_tile), smem, pipeline, producer_state);
        }
        scheduler.advance_to_next_work();
        work_tile = scheduler.get_work_tile_info();
      }
    }
    // Consumer
    else {
      typename Mainloop::TiledMma tiled_mma;
      auto mma_operands = Mainloop::mma_init(smem, mma_thread_id);
      Epilogue epilogue(params.epilogue, EpilogueBarrierBase);
      auto work_tile = scheduler.initial_work_tile_info();
      MUTLASS_PRAGMA_NO_UNROLL
      while (work_tile.is_valid()) {
        if constexpr (StaticProblemK == 0 || IsDirectGrid || !HasCustomTileSchedule)
          __musa_loop_transparent_outermost();

        // The producer skips these tiles too, so no pipeline stages need draining.
        if (work_is_compute_valid(work_tile)) {
          auto block_coord = get_block_coord(work_tile);
          auto accum       = partition_fragment_C(tiled_mma, take<0, 2>(TileShape{}));
          if (StaticProblemK > 0 || ScalePolicyKTileCount > 0 || TmeLoadPolicy::StaticKTiles > 0 || tme_inputs.k_tile_count > 0) {
            auto scale_sources = ScaleLoader::partition_scales(params.mainloop, block_coord, mma_thread_id);
            consume_k_tiles(scale_sources, tme_inputs.k_tile_count, mma_operands, accum, pipeline, consumer_state);
          }
          epilogue.store(problem_shape, block_coord, accum, mma_thread_id, params.ptr_grouped_layout, smem + EpilogueSmemOffsetBytes);
        }
        scheduler.advance_to_next_work();
        work_tile = scheduler.get_work_tile_info();
      }
      epilogue.tail(mma_thread_id);
    }
  }
};

// Preserve existing C++ instantiations that selected TME output with a boolean.
template <GemmType GemmMode,
          class OperandFormatA,
          class OperandFormatB,
          class ElementD,
          class StrideA,
          class StrideB,
          class StrideD,
          class TileShape,
          uint32_t PipelineStages,
          bool UseTmeEpilogue = false,
          class... KernelOptions>
using Mp32BlockScaledGemm = Mp32BlockScaledKernel<GemmMode, OperandFormatA, OperandFormatB, ElementD,
                                                  StrideA, StrideB, StrideD, TileShape, PipelineStages, 0, 0,
                                                  UseTmeEpilogue ? Mp32BlockScaledStore::Tme : Mp32BlockScaledStore::RegisterToGlobalElementwise,
                                                  KernelOptions...>;

// MXFP8 inputs (UE8M0 scales) with an explicit output type.
template <GemmType GemmMode,
          typename ElementD,
          typename StrideA,
          typename StrideB,
          typename StrideD,
          typename TileShape,
          uint32_t PipelineStages,
          bool UseTmeEpilogue = false,
          typename EpiloguePolicy = EpilogueGemm>
using Mp32Mxfp8Gemm = Mp32BlockScaledGemm<GemmMode, mutlass::mx_float8_t<mutlass::float_e4m3_t>, mutlass::mx_float8_t<mutlass::float_e4m3_t>,
                                          ElementD, StrideA, StrideB, StrideD, TileShape, PipelineStages, UseTmeEpilogue, EpiloguePolicy>;

// MXFP4 inputs (UE8M0 scales) with an explicit output type.
template <GemmType GemmMode,
          typename ElementD,
          typename StrideA,
          typename StrideB,
          typename StrideD,
          typename TileShape,
          uint32_t PipelineStages,
          bool UseTmeEpilogue = false,
          typename EpiloguePolicy = EpilogueGemm>
using Mp32Mxfp4Gemm = Mp32BlockScaledGemm<GemmMode, mutlass::mx_float4_t<mutlass::float_e2m1_t>, mutlass::mx_float4_t<mutlass::float_e2m1_t>,
                                          ElementD, StrideA, StrideB, StrideD, TileShape, PipelineStages, UseTmeEpilogue, EpiloguePolicy>;

// MTFP4 inputs (UE4M3 scales) with an explicit output type.
template <GemmType GemmMode,
          typename ElementD,
          typename StrideA,
          typename StrideB,
          typename StrideD,
          typename TileShape,
          uint32_t PipelineStages,
          bool UseTmeEpilogue = false,
          typename EpiloguePolicy = EpilogueGemm>
using Mp32Mtfp4Gemm = Mp32BlockScaledGemm<GemmMode, mutlass::mt_float4_t<mutlass::float_e2m1_t>, mutlass::mt_float4_t<mutlass::float_e2m1_t>,
                                          ElementD, StrideA, StrideB, StrideD, TileShape, PipelineStages, UseTmeEpilogue, EpiloguePolicy>;

}  // namespace mate::deep_gemm
