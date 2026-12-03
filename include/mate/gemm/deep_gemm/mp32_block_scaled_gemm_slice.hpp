#pragma once

#include "mate/gemm/deep_gemm/mp32_block_scaled_gemm.hpp"

namespace mate::deep_gemm {

namespace collective {

// All M/N squads in a K partition read the same staged A/B tiles.
template <class OperandMainloop, class SliceTileShape, int PipelineStages, class CtaTiledMma>
struct Mp32BlockScaledSliceMainloop : OperandMainloop {
  using SliceTiledMma             = typename OperandMainloop::TiledMma;
  using SliceThreadLayout         = typename SliceTiledMma::ThrLayoutVMNK;
  static constexpr int NumKSlices = size<3>(typename CtaTiledMma::ThrLayoutVMNK{});
  using Params                    = typename OperandMainloop::Params;
  using SliceStageStorage         = typename OperandMainloop::SharedStorage;
  using SharedStorage             = SliceStageStorage[NumKSlices];
  using PipelineState             = typename OperandMainloop::PipelineState;
  using DataElementA              = typename CtaTiledMma::ValTypeA;
  using DataElementB              = typename CtaTiledMma::ValTypeB;
  using CtaSqmmaOp                = typename CtaTiledMma::MMA_Op;

  static constexpr bool MultipleMnSquadsPerSlice = OperandMainloop::NumMmaWarpSquads > 1;
  static constexpr int NumBarriersPerKSlice      = MultipleMnSquadsPerSlice ? 2 * PipelineStages : PipelineStages;
  static_assert(PipelineStages >= 2 && is_same_v<CtaSqmmaOp, typename SliceTiledMma::MMA_Op>,
                "K slices require at least two pipeline stages and the same SQMMA instruction as the CTA");
  static_assert(tile_size<0>(CtaTiledMma{}) == size<0>(SliceTileShape{}) && tile_size<1>(CtaTiledMma{}) == size<1>(SliceTileShape{}),
                "Each K slice must cover the full M and N extents of the CTA output tile");
  static_assert(size<2>(typename CtaTiledMma::AtomShape_MNK{}) == size<2>(SliceTileShape{}),
                "Each K-slice stage must cover one SQMMA instruction along K");
  static_assert(sizeof_bits_v<DataElementA> == 8 && sizeof_bits_v<DataElementB> == 8, "K-slice TME loads require 8-bit elements for both A and B");
  static_assert(NumKSlices > 1, "The K-slice mainloop requires more than one K slice per CTA");

  MUTLASS_DEVICE static void
  initialize(int slice_barrier_base, int thread_id_in_slice) {
    if (thread_id_in_slice == 0) {
      MUTLASS_PRAGMA_UNROLL
      for (int stage_id = 0; stage_id < PipelineStages; ++stage_id) {
        mutlass::arch::AsyncTransactionBarrier(slice_barrier_base + stage_id).init(1);
        if constexpr (MultipleMnSquadsPerSlice) {
          mutlass::arch::AsyncBarrier(slice_barrier_base + PipelineStages + stage_id).init(size(SliceTiledMma{}) / mutlass::NumThreadsPerWarp);
        }
      }
    }
  }

  template <class TmeLoadInputs, class TileCoord>
  MUTLASS_DEVICE static auto
  partition_tme(Params const& params, TmeLoadInputs const& tme_inputs, TileCoord const& block_coord, SliceStageStorage& slice_storage) {
    namespace builder       = mutlass::gemm::collective::detail;
    auto smem_layout_atom_a = builder::mp32_ss_smem_selector_A<TCE::Major::K, DataElementA, CtaSqmmaOp, SliceTileShape>();
    auto smem_layout_atom_b = builder::mp32_ss_smem_selector_B<TCE::Major::K, DataElementB, CtaSqmmaOp, SliceTileShape>();
    auto smem_a             = make_tensor(make_smem_ptr(slice_storage.smem_A.begin()),
                                          tile_to_shape(smem_layout_atom_a, append(select<0, 2>(SliceTileShape{}), Int<PipelineStages>{})));
    auto smem_b = make_tensor(make_smem_ptr(slice_storage.smem_B.begin()),
                              tile_to_shape(smem_layout_atom_b, append(select<1, 2>(SliceTileShape{}), Int<PipelineStages>{})));
    auto tme_copy_a = params.tme_load_a.get_slice(0);
    auto tme_copy_b = params.tme_load_b.get_slice(0);
    return make_tuple(tme_copy_a.partition_S(tme_inputs.gmem_tiles_a(_, _, get<0>(block_coord), _, get<3>(block_coord))),
                      tme_copy_b.partition_S(tme_inputs.gmem_tiles_b(_, _, get<1>(block_coord), _, get<3>(block_coord))),
                      tme_copy_a.partition_D(smem_a), tme_copy_b.partition_D(smem_b));
  }

  template <class TmePartitions>
  MUTLASS_DEVICE static void
  load(Params const& params,
       TmePartitions const& tme_partitions,
       int global_k_tile_id,
       int slice_barrier_base,
       int thread_id_in_slice,
       PipelineState& producer_state) {
    if (thread_id_in_slice < mutlass::NumThreadsPerWarp) {
      constexpr int OperandBytesPerStage = (size<0>(SliceTileShape{}) + size<1>(SliceTileShape{})) * size<2>(SliceTileShape{});
      int stage_id                       = producer_state.index();
      if constexpr (MultipleMnSquadsPerSlice) {
        mutlass::arch::AsyncBarrier(slice_barrier_base + PipelineStages + stage_id).wait(producer_state.phase() ^ 1);
      }
      mutlass::arch::AsyncTransactionBarrier stage_ready_barrier(slice_barrier_base + stage_id);
      stage_ready_barrier.expect_transaction(OperandBytesPerStage);
      auto tme_barrier_id = stage_ready_barrier.get_barrier_id();
      copy(params.tme_load_a.with(tme_barrier_id), get<0>(tme_partitions)(_, _, _, global_k_tile_id), get<2>(tme_partitions)(_, _, _, stage_id));
      copy(params.tme_load_b.with(tme_barrier_id), get<1>(tme_partitions)(_, _, _, global_k_tile_id), get<3>(tme_partitions)(_, _, _, stage_id));
      stage_ready_barrier.arrive();
    }
    ++producer_state;
  }

  template <class MmaOperands, class ScaleFragmentA, class ScaleFragmentB, class Accumulator>
  MUTLASS_DEVICE static void
  mma(MmaOperands const& mma_operands,
      ScaleFragmentA const& scale_fragment_a,
      ScaleFragmentB const& scale_fragment_b,
      Accumulator& accum,
      int slice_barrier_base,
      PipelineState& consumer_state) {
    int stage_id = consumer_state.index();
    mutlass::arch::AsyncTransactionBarrier(slice_barrier_base + stage_id).wait(consumer_state.phase());
    mute::gemm(CtaTiledMma{}, make_zip_tensor(get<0>(mma_operands)(_, _, _, stage_id), scale_fragment_a.tensor()),
               make_zip_tensor(get<1>(mma_operands)(_, _, _, stage_id), scale_fragment_b.tensor()), accum);
    warpsquad_commit_batch();
    warpsquad_wait();
    if constexpr (MultipleMnSquadsPerSlice) {
      mutlass::arch::AsyncBarrier(slice_barrier_base + PipelineStages + stage_id).arrive();
    }
    ++consumer_state;
  }
};

// One reducer writes a whole fragment with the existing epilogue. Multiple reducers
// each write their disjoint subset of the SQMMA output coordinates.
template <class OutputEpilogue,
          class SliceTileShape,
          class SliceTiledMma,
          int NumKSlices,
          int NumReducerSlices,
          int StaticProblemM,
          int StaticProblemN>
class Mp32BlockScaledSliceEpilogue {
  static_assert(NumReducerSlices > 0 && NumKSlices % NumReducerSlices == 0, "The reducer slice count must be positive and divide the K slice count");
  static constexpr int ReducerSliceIdStride = NumKSlices / NumReducerSlices;

 public:
  // Returns true for squads that own a reduced output fragment.
  template <class Accumulator, class SharedStorage>
  MUTLASS_DEVICE static bool
  reduce_tile_k(Accumulator& accum, SharedStorage& storage, int k_slice_id, int thread_id_in_slice) {
    constexpr int AccumValuesPerThread = decltype(size(accum))::value;
    constexpr int FirstStoredSliceId   = NumReducerSlices == 1 ? 1 : 0;
    constexpr int ThreadsPerSlice      = size(SliceTiledMma{});
    static_assert(AccumValuesPerThread % NumReducerSlices == 0, "Each reducer slice must own the same number of accumulator values per thread");
    auto partial_sum_layout = make_layout(Shape<Int<ThreadsPerSlice>, Int<AccumValuesPerThread>, Int<NumKSlices - FirstStoredSliceId>>{});
    static_assert(cosize(partial_sum_layout) * sizeof(float) <= sizeof(SharedStorage),
                  "The stored K-slice partial sums must fit in CTA shared memory");
    auto partial_sums = make_tensor(make_smem_ptr(reinterpret_cast<float*>(&storage)), partial_sum_layout);

    // Every squad must finish its last SQMMA before reusing the stage storage.
    __syncthreads();
    if (k_slice_id >= FirstStoredSliceId) {
      MUTLASS_PRAGMA_UNROLL
      for (int fragment_value_id = 0; fragment_value_id < AccumValuesPerThread; ++fragment_value_id)
        partial_sums(thread_id_in_slice, fragment_value_id, k_slice_id - FirstStoredSliceId) = accum(fragment_value_id);
    }
    __syncthreads();

    if (k_slice_id % ReducerSliceIdStride != 0)
      return false;
    MUTLASS_PRAGMA_UNROLL
    for (int reducer_value_id = 0; reducer_value_id < AccumValuesPerThread / NumReducerSlices; ++reducer_value_id) {
      int fragment_value_id = k_slice_id / ReducerSliceIdStride + reducer_value_id * NumReducerSlices;
      float reduced_value   = NumReducerSlices == 1 ? accum(fragment_value_id) : partial_sums(thread_id_in_slice, fragment_value_id, 0);
      MUTLASS_PRAGMA_UNROLL
      for (int source_slice_id = 1; source_slice_id < NumKSlices; ++source_slice_id)
        reduced_value += partial_sums(thread_id_in_slice, fragment_value_id, source_slice_id - FirstStoredSliceId);
      accum(reducer_value_id) = reduced_value;
    }
    return true;
  }

  template <class ProblemShape, class TileCoord, class Accumulator>
  MUTLASS_DEVICE static void
  store(typename OutputEpilogue::Params const& params,
        ProblemShape const& problem_shape,
        TileCoord const& block_coord,
        Accumulator const& accum,
        int k_slice_id,
        int thread_id_in_slice) {
    if constexpr (NumReducerSlices == 1) {
      OutputEpilogue(params, 0).store(problem_shape, block_coord, accum, thread_id_in_slice, nullptr, nullptr);
    } else {
      int m                  = StaticProblemM > 0 ? StaticProblemM : get<0>(problem_shape);
      int n                  = StaticProblemN > 0 ? StaticProblemN : get<1>(problem_shape);
      auto output_tile_shape = take<0, 2>(SliceTileShape{});
      auto thread_mma        = SliceTiledMma{}.get_thread_slice(thread_id_in_slice);
      auto gmem_output       = make_tensor(make_gmem_ptr(params.output_ptr), make_shape(m, n, 1), params.output_stride);
      auto thread_output     = thread_mma.partition_C(local_tile(gmem_output, output_tile_shape,
                                                                 make_coord(get<0>(block_coord), get<1>(block_coord), 0)));
      auto coords_in_tile = thread_mma.partition_C(make_identity_tensor(output_tile_shape));
      int remaining_rows  = m - get<0>(block_coord) * size<0>(output_tile_shape);
      int remaining_cols  = n - get<1>(block_coord) * size<1>(output_tile_shape);
      MUTLASS_PRAGMA_UNROLL
      for (int reducer_value_id = 0; reducer_value_id < size(accum) / NumReducerSlices; ++reducer_value_id) {
        int fragment_value_id = k_slice_id / ReducerSliceIdStride + reducer_value_id * NumReducerSlices;
        if (((StaticProblemM > 0 && StaticProblemM % size<0>(output_tile_shape) == 0) ||
             get<0>(coords_in_tile(fragment_value_id)) < remaining_rows) &&
            ((StaticProblemN > 0 && StaticProblemN % size<1>(output_tile_shape) == 0) ||
             get<1>(coords_in_tile(fragment_value_id)) < remaining_cols)) {
          thread_output(fragment_value_id) = mutlass::bfloat16_t(accum(reducer_value_id));
        }
      }
    }
  }
};

}  // namespace collective

template <class CtaTiledMma,
          int NumReducerSlices,
          GemmType GemmMode,
          class OperandFormatA,
          class OperandFormatB,
          class ElementD,
          class StrideA,
          class StrideB,
          class StrideD,
          class SliceTileShape,
          uint32_t PipelineStages,
          int RequestedInstructionM,
          int RequestedInstructionN,
          Mp32BlockScaledStore OutputStoreMode,
          class EpiloguePolicy,
          class ScaleRecipeA,
          class ScaleRecipeB,
          class TileSchedulerTag,
          int StaticProblemN,
          class ScaleLoadPolicy,
          TME::CacheHint TmeBOuterCacheHint,
          int StaticProblemM = 0,
          class TmeLoadPolicy = Mp32TmeLoadKUnroll<>>
struct Mp32BlockScaledSliceKernel {
  static constexpr int StaticProblemK = (StaticProblemM > 0 && StaticProblemN > 0 && ScaleRecipeA::IsPerRowK32 && ScaleRecipeB::IsPerRowK32)
                                        ? int(size<2>(SliceTileShape{})) * ScaleLoadPolicy::StaticKTiles
                                        : 0;

  using BaseKernel = Mp32BlockScaledKernel<GemmMode, OperandFormatA, OperandFormatB, ElementD, StrideA, StrideB, StrideD,
                                           SliceTileShape, PipelineStages, RequestedInstructionM, RequestedInstructionN,
                                           OutputStoreMode, EpiloguePolicy, ScaleRecipeA, ScaleRecipeB, TileSchedulerTag, StaticProblemN,
                                           ScaleLoadPolicy, TmeBOuterCacheHint, StaticProblemM, TmeLoadPolicy, StaticProblemK>;

  using Mainloop = collective::Mp32BlockScaledSliceMainloop<typename BaseKernel::Mainloop, SliceTileShape, PipelineStages, CtaTiledMma>;
  static constexpr int NumKSlices = Mainloop::NumKSlices;
  using Epilogue                  = collective::Mp32BlockScaledSliceEpilogue<typename BaseKernel::Epilogue, SliceTileShape,
                                                                             typename Mainloop::SliceTiledMma, NumKSlices,
                                                                             NumReducerSlices, StaticProblemM, StaticProblemN>;
  using ScaleLoader   = typename BaseKernel::ScaleLoader;
  using PipelineState = typename Mainloop::PipelineState;
  using Arguments     = typename BaseKernel::Arguments;
  using Params        = typename BaseKernel::Params;

  union SharedStorage {
    typename Mainloop::SharedStorage operand_stages_by_slice;
    float partial_sums[size<0>(SliceTileShape{}) * size<1>(SliceTileShape{}) * (NumKSlices - int(NumReducerSlices == 1))];
  };

  static constexpr bool IsDirectGrid              = BaseKernel::IsDirectGrid;
  static constexpr int MaxThreadsPerBlock         = size(CtaTiledMma{});
  static constexpr int NumMmaWarpSquads           = MaxThreadsPerBlock / mutlass::NumThreadsPerWarpSquad;
  static constexpr int MinBlocksPerMultiprocessor = 1;
  static constexpr int SmemAlignmentBytes         = Mainloop::SmemAlignmentBytes;
  static constexpr int SharedStorageSize          = sizeof(SharedStorage);
  static constexpr int NumBarriers                = Mainloop::NumBarriersPerKSlice * NumKSlices;
  static_assert(GemmMode == GemmType::Normal && is_same_v<EpiloguePolicy, EpilogueGemm> && is_same_v<ElementD, mutlass::bfloat16_t> &&
                    TmeLoadPolicy::KTilesPerGroup == 1,
                "K slices require normal GEMM, the standard epilogue, BF16 output, and one K tile per TME load group");
  static_assert(mutlass::gemm::detail::is_major<1, StrideA>() && mutlass::gemm::detail::is_major<1, StrideB>(),
                "Each squad loads K-major MXFP8 operands");
  static_assert(OutputStoreMode == Mp32BlockScaledStore::RegisterToGlobalElementwise ||
                    (OutputStoreMode == Mp32BlockScaledStore::LsuBf16x8 && NumReducerSlices == 1),
                "K slices use elementwise output, or an eight-value LSU store with a single reducer slice");
  static_assert(MaxThreadsPerBlock <= 1024 && SharedStorageSize <= 256 * 1024, "Each CTA must fit within 1024 threads and 256 KiB of shared memory");
  static_assert(NumBarriers + mutlass::arch::AsyncBarrier::ReservedAsyncBarrierCount <=
                    mutlass::arch::AsyncBarrier::HardwareMaxNumAsyncTransactionBarriers,
                "All K-slice barriers plus the reserved barriers must fit the MP32 hardware limit");

  static bool
  can_implement(Arguments const& args) {
    return (StaticProblemN == 0 || args.n == StaticProblemN) && BaseKernel::can_implement(args);
  }
  static Params
  to_underlying_arguments(Arguments const& args) {
    return BaseKernel::to_underlying_arguments(args);
  }
  static dim3
  get_grid_shape(Params const& params) {
    return BaseKernel::get_grid_shape(params);
  }

 private:
  using Operand = mutlass::gemm::Operand;

  template <Operand OperandId, class ThreadScaleSource, int NumScaleSlots>
  MUTLASS_DEVICE static void
  preload_scale(C<OperandId> operand_tag,
                ThreadScaleSource const& scale_source,
                int k_slice_id,
                int slice_k_tile_count,
                typename ThreadScaleSource::RegisterFragment (&scale_buffer)[NumScaleSlots]) {
    // The existing LSU primitive accepts the global K tile for either operand.
    using SingleTileScaleLoader = typename Mainloop::template Mp32BlockScaledLoadScale<Mp32DoubleBufferedScales<>>;
    if constexpr (ScaleLoadPolicy::template Mode<OperandId> == Mp32ScaleLoad::PreloadAll) {
      MUTLASS_PRAGMA_UNROLL
      for (int k_tile_in_slice = 0; k_tile_in_slice < NumScaleSlots; ++k_tile_in_slice) {
        if (k_tile_in_slice < slice_k_tile_count) {
          SingleTileScaleLoader::load_scale(operand_tag, scale_source, k_slice_id + k_tile_in_slice * NumKSlices, scale_buffer[k_tile_in_slice]);
          if constexpr (OperandId == Operand::kB)
            scale_buffer[k_tile_in_slice].keep_packed();
        }
      }
    } else {
      ScaleLoader::load_scale(operand_tag, scale_source, k_slice_id, scale_buffer[0]);
    }
  }

  template <class ScaleSourceA, class ScaleSourceB, class TmePartitions, class MmaOperands, class Accumulator>
  MUTLASS_DEVICE static void
  consume_k_tiles(tuple<ScaleSourceA, ScaleSourceB> const& scale_sources,
                  int k_tile_count,
                  typename Mainloop::Params const& params,
                  TmePartitions const& tme_partitions,
                  MmaOperands const& mma_operands,
                  Accumulator& accum,
                  int k_slice_id,
                  int thread_id_in_slice,
                  PipelineState& consumer_state) {
    using OperandATag                   = C<Operand::kA>;
    using OperandBTag                   = C<Operand::kB>;
    constexpr int ScalePolicyKTileCount = ScaleLoadPolicy::StaticKTiles;
    constexpr int MaxKTilesPerSlice     = ceil_div(ScalePolicyKTileCount, NumKSlices);
    constexpr bool PreloadAllScalesA    = ScaleLoadPolicy::template Mode<Operand::kA> == Mp32ScaleLoad::PreloadAll;
    constexpr bool PreloadAllScalesB    = ScaleLoadPolicy::template Mode<Operand::kB> == Mp32ScaleLoad::PreloadAll;
    typename ScaleSourceA::RegisterFragment scale_buffer_a[PreloadAllScalesA ? MaxKTilesPerSlice : 2];
    typename ScaleSourceB::RegisterFragment scale_buffer_b[PreloadAllScalesB ? MaxKTilesPerSlice : 2];
    auto const& [scale_source_a, scale_source_b] = scale_sources;
    int slice_k_tile_count                       = k_tile_count / NumKSlices + (k_slice_id < k_tile_count % NumKSlices);
    int slice_barrier_base                       = k_slice_id * Mainloop::NumBarriersPerKSlice;
    auto global_k_tile_ids = make_tensor(counting_iterator<int>{k_slice_id}, make_layout(slice_k_tile_count, Int<NumKSlices>{}));
    auto producer_state    = consumer_state;
    Mainloop::load(params, tme_partitions, global_k_tile_ids(0), slice_barrier_base, thread_id_in_slice, producer_state);
    preload_scale(OperandATag{}, scale_source_a, k_slice_id, slice_k_tile_count, scale_buffer_a);
    if constexpr (PreloadAllScalesA && PreloadAllScalesB)
      asm volatile("" ::: "memory");
    preload_scale(OperandBTag{}, scale_source_b, k_slice_id, slice_k_tile_count, scale_buffer_b);
    int k_tile_in_slice = 0;
#pragma unroll(MaxKTilesPerSlice > 1 ? MaxKTilesPerSlice / 2 : 1)
    for (; k_tile_in_slice + 1 < slice_k_tile_count; k_tile_in_slice += 2) {
      int const first_scale_slot_a = PreloadAllScalesA ? k_tile_in_slice : 0;
      int const first_scale_slot_b = PreloadAllScalesB ? k_tile_in_slice : 0;
      Mainloop::load(params, tme_partitions, global_k_tile_ids(k_tile_in_slice + 1), slice_barrier_base, thread_id_in_slice, producer_state);
      ScaleLoader::load_scale(OperandATag{}, scale_source_a, global_k_tile_ids(k_tile_in_slice + 1), scale_buffer_a[1]);
      ScaleLoader::load_scale(OperandBTag{}, scale_source_b, global_k_tile_ids(k_tile_in_slice + 1), scale_buffer_b[1]);
      Mainloop::mma(mma_operands, scale_buffer_a[first_scale_slot_a], scale_buffer_b[first_scale_slot_b], accum, slice_barrier_base, consumer_state);
      if (k_tile_in_slice + 2 < slice_k_tile_count) {
        Mainloop::load(params, tme_partitions, global_k_tile_ids(k_tile_in_slice + 2), slice_barrier_base, thread_id_in_slice, producer_state);
        ScaleLoader::load_scale(OperandATag{}, scale_source_a, global_k_tile_ids(k_tile_in_slice + 2), scale_buffer_a[0]);
        ScaleLoader::load_scale(OperandBTag{}, scale_source_b, global_k_tile_ids(k_tile_in_slice + 2), scale_buffer_b[0]);
      }
      Mainloop::mma(mma_operands, scale_buffer_a[first_scale_slot_a + 1],
                    scale_buffer_b[first_scale_slot_b + 1], accum, slice_barrier_base, consumer_state);
    }
    if (k_tile_in_slice < slice_k_tile_count)
      Mainloop::mma(mma_operands, scale_buffer_a[PreloadAllScalesA ? k_tile_in_slice : 0],
                    scale_buffer_b[PreloadAllScalesB ? k_tile_in_slice : 0], accum, slice_barrier_base, consumer_state);
  }

 public:
  MUTLASS_DEVICE void
  operator()(Params const& params, char* smem) {
    auto thread_coord_vmnk = CtaTiledMma{}.get_thr_layout_vmnk().get_flat_coord(threadIdx.x);
    int k_slice_id         = get<3>(thread_coord_vmnk);
    // The operand views select one K slice. Project the CTA thread coordinate onto its M/N plane.
    int thread_id_in_slice = typename Mainloop::SliceThreadLayout{}(get<0>(thread_coord_vmnk), get<1>(thread_coord_vmnk),
                                                                    get<2>(thread_coord_vmnk), _0{});
    mutlass::arch::allocate_async_barriers(NumBarriers);
    Mainloop::initialize(k_slice_id * Mainloop::NumBarriersPerKSlice, thread_id_in_slice);
    __syncthreads();

    auto& cta_storage   = *reinterpret_cast<SharedStorage*>(smem);
    auto& slice_storage = cta_storage.operand_stages_by_slice[k_slice_id];
    auto mma_operands   = Mainloop::mma_init(reinterpret_cast<char*>(&slice_storage), thread_id_in_slice);
    auto problem_shape  = make_shape(params.m, params.n, params.k, params.num_groups);
    auto tme_inputs     = Mainloop::load_init(problem_shape, params.mainloop);
    auto scheduler      = params.make_scheduler();
    auto work_tile      = scheduler.initial_work_tile_info();
    PipelineState consumer_state;
    // A transparent-loop hint here makes MTCC copy the TME descriptors into per-thread private memory.
    MUTLASS_PRAGMA_NO_UNROLL
    while (work_tile.is_valid()) {
      auto block_coord = BaseKernel::get_block_coord(work_tile);
      if constexpr (StaticProblemM > 0 && StaticProblemM <= BaseKernel::BlockM)
        get<0>(block_coord) = 0;
      auto accum = partition_fragment_C(CtaTiledMma{}, take<0, 2>(SliceTileShape{}));
      clear(accum);
      int total_k_tiles = ScaleLoadPolicy::StaticKTiles > 0 ? ScaleLoadPolicy::StaticKTiles : tme_inputs.k_tile_count;
      if (k_slice_id < total_k_tiles) {
        auto scale_sources  = ScaleLoader::partition_scales(params.mainloop, block_coord, thread_id_in_slice);
        auto tme_partitions = Mainloop::partition_tme(params.mainloop, tme_inputs, block_coord, slice_storage);
        consume_k_tiles(scale_sources, total_k_tiles, params.mainloop, tme_partitions,
                        mma_operands, accum, k_slice_id, thread_id_in_slice, consumer_state);
      }
      if (Epilogue::reduce_tile_k(accum, cta_storage, k_slice_id, thread_id_in_slice)) {
        Epilogue::store(params.epilogue, problem_shape, block_coord, accum, k_slice_id, thread_id_in_slice);
      }
      scheduler.advance_to_next_work();
      work_tile = scheduler.get_work_tile_info();
      if constexpr (!IsDirectGrid) {
        if (work_tile.is_valid())
          __syncthreads();  // Finish reading partial sums before loading the next tile.
      }
    }
  }
};

}  // namespace mate::deep_gemm
