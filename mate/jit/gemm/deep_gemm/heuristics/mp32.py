"""Tile selection for normal MP32 BF16 and MXFP8 GEMM."""

from dataclasses import replace
from typing import Literal, NamedTuple, Optional

from mate.jit.gemm.deep_gemm.heuristics.config import (
    GEMM_TYPE_NORMAL,
    GemmConfig,
    GemmDesc,
    Layout,
    LayoutInfo,
    Mp32ScaleLoadConfig,
    Mp32TileKPartition,
    Mp32TmeLoadConfig,
    StorageConfig,
    PipelineConfig,
    LaunchConfig,
)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


class MP32ArchSpec:
    """Rank feasible layouts by work distribution and tile geometry.

    Waves describe assigned work, not multi-CTA residency or kernel latency.
    """

    _SMEM_CAPACITY = 256 * 1024
    _MAX_STAGES = 31
    # Conservative search policy, not a kernel legality limit. Larger CTAs
    # remain available through explicit configuration for experiments.
    _MAX_AUTO_MMA_SQUADS = 4
    _MAX_PINGPONG_MMA_SQUADS = 2

    # Experimental candidate axes; large-M/small-N tiles are outside the search.
    _TILE_M_EXTENTS = (32, 64, 96, 128, 192, 256)
    _TILE_N_EXTENTS = (32, 64, 96, 128, 192, 256, 384, 512)
    # Keep the measured automatic policy separate from experimental candidates.
    _AUTO_TILE_N_EXTENTS = (32, 64, 128, 256, 384, 512)
    _MAX_THREADS = 1024
    _AUTO_TILE_K_BYTES = 128

    @staticmethod
    def supported_schedules(kind: str) -> tuple[str, ...]:
        return ("normal", "pingpong") if kind in ("bf16", "fp16") else ("normal",)

    @staticmethod
    def supports(desc: GemmDesc) -> bool:
        if not (
            desc.arch == "3.2"
            and desc.gemm_type == GEMM_TYPE_NORMAL
            and desc.major_a_mode == desc.major_b_mode == "K"
            and min(desc.m, desc.n, desc.k) > 0
        ):
            return False
        # Operand dtypes and scale layout are normalized before GemmDesc creation.
        if desc.kind in ("bf16", "fp16"):
            return desc.dtype_d in ("bf16", "fp16", "fp32")
        if desc.kind == "fp8":
            return desc.dtype_d in ("bf16", "fp16", "fp32")
        return False

    @staticmethod
    def get_num_mps(desc: GemmDesc) -> int:
        if desc.num_mps is None or desc.num_mps <= 0:
            return 0
        if desc.physical_num_mps is None:
            return desc.num_mps
        return max(0, min(desc.num_mps, desc.physical_num_mps))

    @staticmethod
    def get_layout_candidates(desc: GemmDesc) -> tuple[Layout, ...]:
        """Generate feasible layouts for runtime selection."""
        if not MP32ArchSpec.supports(desc):
            return ()

        # TME and LSU candidates both require K aligned to one 32-bit MMA atom.
        if desc.k % (32 // desc.get_mma_element_bits()):
            return ()

        # TileM is fixed from M; small-M policies can select a different complete
        # plan before reaching this fallback.
        if desc.m <= 32:
            tile_m = 32
        elif desc.m <= 64:
            tile_m = 64
        elif desc.m <= 128:
            tile_m = 128
        else:
            tile_m = 256

        tk_128b = MP32ArchSpec._AUTO_TILE_K_BYTES * 8 // desc.get_mma_element_bits()
        tk_256b = 256 * 8 // desc.get_mma_element_bits()

        max_tile_n = _ceil_div(desc.n, 32) * 32

        layouts = []
        for tile_n in MP32ArchSpec._AUTO_TILE_N_EXTENTS:
            if tile_n > max_tile_n:
                break
            if tile_m * tile_n > 128 * 128 * MP32ArchSpec._MAX_AUTO_MMA_SQUADS:
                break
            tile_ks = [tk_128b]
            if tile_m * tile_n <= 16384 and desc.k >= tk_256b:
                tile_ks.append(tk_256b)
            for tile_k in tile_ks:
                layout = Layout(tile_m, tile_n, tile_k)
                launch = MP32ArchSpec.get_launch_config(desc, layout)
                if launch.num_mma_warp_squads > MP32ArchSpec._MAX_AUTO_MMA_SQUADS:
                    continue
                if launch.num_threads > MP32ArchSpec._MAX_THREADS:
                    continue

                for use_tme in (True, False):
                    if use_tme and desc.n % (4 if desc.dtype_d == "fp32" else 8):
                        continue
                    candidate = replace(layout, use_tme_epilogue=use_tme)
                    storage = MP32ArchSpec.get_storage_config(desc, candidate)
                    if use_tme and desc.dtype_d == "fp32":
                        tme_limit = MP32ArchSpec.get_max_stages(candidate, storage)
                        lsu_storage = MP32ArchSpec.get_storage_config(desc, layout)
                        lsu_limit = MP32ArchSpec.get_max_stages(layout, lsu_storage)
                        if tme_limit < 3 and lsu_limit >= 4:
                            continue
                    if (
                        MP32ArchSpec.get_pipeline_config(desc, candidate, storage)
                        is None
                    ):
                        continue
                    layouts.append(candidate)
        return tuple(layouts)

    @staticmethod
    def get_layout_error(desc: GemmDesc, layout: Layout) -> Optional[str]:
        """Kernel legality, independent of the conservative automatic search."""
        if min(layout.tile_m, layout.tile_n, layout.tile_k) <= 0:
            return "Tile extents must be positive"
        im, inn, _ = layout.mp32_instruction_shape()
        if im not in (32, 64, 128) or inn not in (32, 64, 128):
            return "MMA M/N must be 32, 64 or 128"
        if layout.tile_m % im or layout.tile_n % inn:
            return "MMA M/N must divide the tile"
        allowed_k = (
            (16, 32, 64, 128)
            if desc.kind in ("bf16", "fp16")
            else (32, 64, 128, 256, 512)
            if desc.kind in ("fp4", "mtfp4")
            else (32, 64, 128, 256)
        )
        if layout.tile_k not in allowed_k:
            return "MMA TileK is unsupported for the input dtype"
        if layout.schedule not in MP32ArchSpec.supported_schedules(desc.kind):
            return "Unsupported MP32 schedule"
        squads = (layout.tile_m // im) * (layout.tile_n // inn)
        if (
            layout.schedule == "pingpong"
            and squads > MP32ArchSpec._MAX_PINGPONG_MMA_SQUADS
        ):
            return "Pingpong supports at most two squads per consumer group"
        if layout.tile_k_partition.slices > 1 and (
            desc.kind != "fp8" or layout.schedule != "normal" or layout.use_tme_epilogue
        ):
            return "Sliced K requires normal-schedule MXFP8 and a direct store"
        if (
            MP32ArchSpec.get_launch_config(desc, layout).num_threads
            > MP32ArchSpec._MAX_THREADS
        ):
            return "MP32 CTA exceeds 1024 threads"
        if layout.use_tme_epilogue and desc.n % (4 if desc.dtype_d == "fp32" else 8):
            return "TME output requires an aligned row stride"
        if desc.k % (32 // desc.get_mma_element_bits()):
            return "K must align to a 32-bit MMA atom"
        return None

    @staticmethod
    def get_storage_config(desc: GemmDesc, layout: Layout) -> StorageConfig:
        """Derive A/B stages and optional per-group TME output buffers."""
        fixed_bytes = 0
        alignment = 256
        if layout.use_tme_epilogue:
            im, inn, _ = layout.mp32_instruction_shape()
            squads = (layout.tile_m // im) * (layout.tile_n // inn)
            # only support bf16 fp16 fp32 output type
            output_bytes = 4 if desc.dtype_d == "fp32" else 2
            # Match Mp32TmeEpilogue: SG=16B, SS capped at 256B.
            row_bytes = inn * output_bytes
            swizzle_bits = min(4, (row_bytes // 16).bit_length() - 1)
            alignment = 1 << (4 + swizzle_bits + max(3, swizzle_bits))
            groups = 2 if layout.schedule == "pingpong" else 1
            fixed_bytes = groups * squads * min(im, 64) * inn * output_bytes
        return StorageConfig(
            load_block_m=layout.tile_m,
            load_block_n=layout.tile_n,
            smem_bytes_per_stage=(layout.tile_m + layout.tile_n)
            * layout.tile_k
            * layout.tile_k_partition.slices
            * desc.get_mma_element_bits()
            // 8,
            smem_fixed_bytes=fixed_bytes,
            smem_alignment=alignment,
        )

    @staticmethod
    def get_max_stages(layout: Layout, storage: StorageConfig) -> int:
        """Maximum depth permitted by shared memory and barrier resources."""
        # align_up(mainloop_bytes, alignment) must fit before fixed buffers.
        available = MP32ArchSpec._SMEM_CAPACITY - storage.smem_fixed_bytes
        aligned_capacity = (
            available // storage.smem_alignment
        ) * storage.smem_alignment
        capacity = aligned_capacity // storage.smem_bytes_per_stage
        instruction_m, instruction_n, _ = layout.mp32_instruction_shape()
        mn_squads_per_slice = (layout.tile_m // instruction_m) * (
            layout.tile_n // instruction_n
        )
        if layout.tile_k_partition.slices > 1:
            # Each K partition has a ready barrier and, for shared stages, an empty barrier.
            barriers_per_stage = layout.tile_k_partition.slices * (
                2 if mn_squads_per_slice > 1 else 1
            )
            return min(MP32ArchSpec._MAX_STAGES, capacity, 63 // barriers_per_stage)
        # Pipeline state persists across work tiles, so a short K loop alone
        # must not exclude deeper pipelines that prefetch the next work tile.
        groups = 2 if layout.schedule == "pingpong" else 1
        order_barriers = 4 if groups == 2 else 0
        epilogue_barriers = (
            groups * mn_squads_per_slice if layout.use_tme_epilogue else 0
        )
        barrier_limit = (63 - order_barriers - epilogue_barriers) // 2
        return min(MP32ArchSpec._MAX_STAGES, capacity, barrier_limit)

    @staticmethod
    def get_pipeline_config(
        desc: GemmDesc,
        layout: Layout,
        storage: StorageConfig,
        *,
        stages: Optional[int] = None,
    ) -> Optional[PipelineConfig]:
        """Use the maximum legal depth by default, or validate an explicit depth."""
        if MP32ArchSpec.get_layout_error(desc, layout) is not None:
            return None
        limit = MP32ArchSpec.get_max_stages(layout, storage)
        if stages is None:
            stages = limit
        if not 2 <= stages <= limit:
            return None
        mainloop_bytes = storage.smem_bytes_per_stage * stages
        partition = layout.tile_k_partition
        if partition.slices > 1:
            num_stored_k_slices = partition.slices - int(partition.reducers == 1)
            partial_sum_storage_bytes = (
                layout.tile_m * layout.tile_n * num_stored_k_slices * 4
            )
            mainloop_bytes = max(mainloop_bytes, partial_sum_storage_bytes)
        alignment = storage.smem_alignment
        smem_size = (
            _ceil_div(mainloop_bytes, alignment) * alignment + storage.smem_fixed_bytes
        )
        if smem_size > MP32ArchSpec._SMEM_CAPACITY:
            return None
        return PipelineConfig(stages, smem_size)

    @staticmethod
    def get_launch_config(
        desc: GemmDesc, layout: Layout, grid_mode: str = "persistent", num_ctas: int = 0
    ) -> LaunchConfig:
        """Derive the per-CTA thread roles for a supported layout."""
        im, inn, _ = layout.mp32_instruction_shape()
        mma_squads = (layout.tile_m // im) * (layout.tile_n // inn)
        groups = 2 if layout.schedule == "pingpong" else 1
        mma_squads *= layout.tile_k_partition.slices
        load_squads = int(layout.tile_k_partition.slices == 1)
        return LaunchConfig(
            num_threads=(load_squads + groups * mma_squads) * 128,
            num_load_warp_squads=load_squads,
            num_mma_warp_squads=mma_squads,
            num_consumer_groups=groups,
            grid_mode=grid_mode,
            num_ctas=num_ctas,
        )

    @staticmethod
    def get_layout_info(desc: GemmDesc, config: GemmConfig) -> LayoutInfo:
        """Score a generated plan without changing it."""
        layout = config.layout
        num_tiles = _ceil_div(desc.m, layout.tile_m) * _ceil_div(desc.n, layout.tile_n)
        num_mps = MP32ArchSpec.get_num_mps(desc)
        work_slots = min(num_mps, num_tiles)
        # Work assignment only; waves do not model multiple resident CTAs per MP.
        num_waves = _ceil_div(num_tiles, work_slots)
        last_wave_tiles = num_tiles - (num_waves - 1) * work_slots
        last_wave_util = last_wave_tiles / num_mps
        return LayoutInfo(
            layout=layout,
            num_waves=num_waves,
            last_wave_util=last_wave_util,
        )

    @staticmethod
    def compare(a: LayoutInfo, b: LayoutInfo) -> bool:
        """Prefer fewer waves, a fuller tail, smaller tile edges, then area."""
        if a.num_waves != b.num_waves:
            return a.num_waves < b.num_waves
        if a.last_wave_util != b.last_wave_util:
            return a.last_wave_util > b.last_wave_util

        a_edges = a.layout.tile_m + a.layout.tile_n
        b_edges = b.layout.tile_m + b.layout.tile_n
        if a_edges != b_edges:
            return a_edges < b_edges
        return a.layout.tile_m * a.layout.tile_n < b.layout.tile_m * b.layout.tile_n


POLICY_VERSION = "mp32-four-tier-v2"

_TileShape = tuple[int, int, int]


class _Mxfp8Preset(NamedTuple):
    cta_tile: _TileShape
    tile_schedule: str
    num_ctas: int
    store: str
    scale_load: Mp32ScaleLoadConfig = Mp32ScaleLoadConfig()
    tme_b_outer_cache_hint: str = "normal"
    tme_k_tiles_per_group: int = 1
    tile_k_partition: Mp32TileKPartition = Mp32TileKPartition()
    static_output_stride: bool = False
    retire_idle_tme_warps: bool = False


_PRELOAD_K10 = Mp32ScaleLoadConfig("preload_all", k_tiles=10)
_DOUBLE_BUFFER_K5 = Mp32ScaleLoadConfig("double_buffered", k_tiles=5)


# Measured on 48 MPs. Each row binds a logical shape to its independent choices.
# fmt: off
_MXFP8_PRESETS = {
    (24, 1536, 5120):     _Mxfp8Preset((32, 32, 256),    "direct_mn", 48, "RegisterToGlobalElementwise", Mp32ScaleLoadConfig(k_tiles=20), tile_k_partition=Mp32TileKPartition(8, 8)),
    (20, 1792, 5120):     _Mxfp8Preset((32, 32, 256),    "direct_mn", 56, "RegisterToGlobalElementwise", Mp32ScaleLoadConfig(k_tiles=20), tile_k_partition=Mp32TileKPartition(4, 4)),
    (24, 1792, 5120):     _Mxfp8Preset((32, 32, 256),    "direct_mn", 56, "RegisterToGlobalElementwise", Mp32ScaleLoadConfig(k_tiles=20), tile_k_partition=Mp32TileKPartition(4, 4)),
    (20, 4608, 5120):     _Mxfp8Preset((32, 32, 256),    "direct_n", 144, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=5),
    (24, 4608, 5120):     _Mxfp8Preset((32, 32, 256),    "direct_n", 144, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=5),
    (20, 5120, 2304):     _Mxfp8Preset((32, 32, 256),    "direct_n", 160, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=3),
    (24, 5120, 2304):     _Mxfp8Preset((32, 32, 256),    "direct_n", 160, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=3),
    (1, 5120, 8192):      _Mxfp8Preset((32, 32, 256),    "direct_n", 160, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=8),
    (4, 5120, 8192):      _Mxfp8Preset((32, 32, 256),    "direct_n", 160, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=8),
    (7, 5120, 8192):      _Mxfp8Preset((32, 32, 256),    "direct_n", 160, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=8),
    (20, 5120, 8192):     _Mxfp8Preset((32, 32, 256),    "direct_n", 160, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=8),
    (24, 5120, 8192):     _Mxfp8Preset((32, 32, 256),    "direct_n", 160, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=8),
    (33, 5120, 8192):     _Mxfp8Preset((64, 96, 256),    "direct_mn", 54, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=8),
    (127, 5120, 8192):    _Mxfp8Preset((128, 128, 256),  "direct_mn", 40, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=8),
    (128, 5120, 8192):    _Mxfp8Preset((128, 128, 256),  "direct_mn", 40, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=8),
    # The reference warp-specialized TME load uses its ordinary B descriptor for this shape.
    (129, 5120, 8192):    _Mxfp8Preset((128, 128, 128),  "direct_mn", 80, "Tme", Mp32ScaleLoadConfig(k_tiles=64), tme_k_tiles_per_group=8),
    (256, 5120, 8192):    _Mxfp8Preset((128, 256, 128),  "direct_mn", 40, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=8),
    (512, 5120, 8192):    _Mxfp8Preset((256, 256, 128),  "direct_mn", 40, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=8),
    (1024, 5120, 8192):   _Mxfp8Preset((256, 256, 128),  "persistent_m4", 48, "LsuBf16x8", tme_k_tiles_per_group=8),
    (2048, 5120, 8192):   _Mxfp8Preset((256, 256, 128),  "persistent_m4", 48, "LsuBf16x8", tme_k_tiles_per_group=8),
    (4096, 5120, 8192):   _Mxfp8Preset((256, 256, 128),  "persistent_m4", 48, "LsuBf16x8", tme_k_tiles_per_group=8),
    (8192, 5120, 8192):   _Mxfp8Preset((256, 256, 128),  "persistent_m4", 48, "LsuBf16x8", tme_k_tiles_per_group=8),
    (24, 5120, 15360):    _Mxfp8Preset((32, 32, 256),    "direct_n", 160, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=6),
    (24, 25600, 6144):    _Mxfp8Preset((32, 192, 128),   "direct_n", 134, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=8),
    (1, 32768, 1280):     _Mxfp8Preset((32, 384, 128),   "direct_n", 86, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=10),
    (4, 32768, 1280):     _Mxfp8Preset((32, 256, 128),   "direct_n", 128, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=10),
    (7, 32768, 1280):     _Mxfp8Preset((32, 256, 128),   "direct_n", 128, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=10),
    (20, 32768, 1280):    _Mxfp8Preset((32, 256, 128),   "direct_n", 128, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=10),
    (24, 32768, 1280):    _Mxfp8Preset((32, 256, 128),   "direct_n", 128, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=10, static_output_stride=True),
    (33, 32768, 1280):    _Mxfp8Preset((64, 384, 128),   "direct_mn", 86, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=10),
    (127, 32768, 1280):   _Mxfp8Preset((128, 384, 128),  "persistent_m1", 48, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=10),
    (128, 32768, 1280):   _Mxfp8Preset((128, 384, 128),  "persistent_m1", 48, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=10),
    (129, 32768, 1280):   _Mxfp8Preset((256, 256, 128),  "persistent_m1", 48, "PermuteN", _PRELOAD_K10, tme_k_tiles_per_group=10),
    (256, 32768, 1280):   _Mxfp8Preset((256, 256, 128),  "persistent_m1", 48, "PermuteN", _PRELOAD_K10, tme_k_tiles_per_group=10),
    (512, 32768, 1280):   _Mxfp8Preset((256, 256, 128),  "persistent_m2", 48, "PermuteN", _PRELOAD_K10, tme_k_tiles_per_group=10),
    (1024, 32768, 1280):  _Mxfp8Preset((256, 256, 256),  "persistent_m4", 48, "PermuteN", _DOUBLE_BUFFER_K5, tme_k_tiles_per_group=5),
    (2048, 32768, 1280):  _Mxfp8Preset((256, 256, 256),  "persistent_m2", 48, "PermuteN", _DOUBLE_BUFFER_K5, tme_k_tiles_per_group=5, static_output_stride=True, retire_idle_tme_warps=True),
    (4096, 32768, 1280):  _Mxfp8Preset((256, 256, 256),  "persistent_m2", 48, "PermuteN", _DOUBLE_BUFFER_K5, tme_k_tiles_per_group=5),
    (8192, 32768, 1280):  _Mxfp8Preset((256, 256, 256),  "persistent_m2", 48, "PermuteN", _DOUBLE_BUFFER_K5, tme_k_tiles_per_group=5),
    (1, 36864, 1280):     _Mxfp8Preset((32, 256, 128),   "direct_n", 144, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=10),
    (4, 36864, 1280):     _Mxfp8Preset((32, 256, 128),   "direct_n", 144, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=10),
    (7, 36864, 1280):     _Mxfp8Preset((32, 256, 128),   "direct_n", 144, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=10),
    (24, 36864, 1280):    _Mxfp8Preset((32, 384, 128),   "direct_n", 96, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=10, static_output_stride=True),
    (33, 36864, 1280):    _Mxfp8Preset((64, 384, 128),   "direct_mn", 96, "LsuBf16x8", tme_b_outer_cache_hint="none", tme_k_tiles_per_group=10),
    (127, 36864, 1280):   _Mxfp8Preset((128, 384, 128),  "persistent_m1", 48, "LsuBf16x8", _PRELOAD_K10, tme_b_outer_cache_hint="none", tme_k_tiles_per_group=10),
    (128, 36864, 1280):   _Mxfp8Preset((128, 384, 128),  "direct_mn", 96, "PermuteN", _PRELOAD_K10, tme_b_outer_cache_hint="none", tme_k_tiles_per_group=10, static_output_stride=True),
    (129, 36864, 1280):   _Mxfp8Preset((256, 256, 128),  "persistent_m1", 48, "PermuteN", _PRELOAD_K10, tme_k_tiles_per_group=10),
    (256, 36864, 1280):   _Mxfp8Preset((256, 256, 128),  "persistent_m1", 48, "PermuteN", _PRELOAD_K10, tme_k_tiles_per_group=10),
    (512, 36864, 1280):   _Mxfp8Preset((256, 256, 128),  "persistent_m2", 48, "PermuteN", _PRELOAD_K10, tme_k_tiles_per_group=10),
    (1024, 36864, 1280):  _Mxfp8Preset((256, 256, 128),  "persistent_m4", 48, "PermuteN", _PRELOAD_K10, tme_k_tiles_per_group=10),
    (2048, 36864, 1280):  _Mxfp8Preset((256, 256, 256),  "persistent_m4", 48, "PermuteN", _DOUBLE_BUFFER_K5, tme_k_tiles_per_group=5),
    (4096, 36864, 1280):  _Mxfp8Preset((256, 256, 256),  "persistent_m2", 48, "PermuteN", _DOUBLE_BUFFER_K5, tme_k_tiles_per_group=5),
    (8192, 36864, 1280):  _Mxfp8Preset((256, 256, 256),  "persistent_m2", 48, "PermuteN", _DOUBLE_BUFFER_K5, tme_k_tiles_per_group=5),
}
# fmt: on
MP32_MXFP8_CTA_BY_SHAPE = {
    shape: preset.cta_tile for shape, preset in _MXFP8_PRESETS.items()
}


def get_mxfp8_preset(m: int, n: int, k: int) -> Optional[_Mxfp8Preset]:
    return _MXFP8_PRESETS.get((m, n, k))


def _select_mxfp8_cta_tile(desc: GemmDesc, num_mps: int) -> Optional[_TileShape]:
    if (
        (desc.kind, desc.dtype_a, desc.dtype_b, desc.dtype_d)
        != ("fp8", "e4m3", "e4m3", "bf16")
        or desc.scale_recipe_a != (1, 32)
        or desc.scale_recipe_b != (1, 32)
        or num_mps not in (0, 48)
        or desc.physical_num_mps not in (None, 48)
    ):
        return None
    return MP32_MXFP8_CTA_BY_SHAPE.get((desc.m, desc.n, desc.k))


# The block-scaled SS mainloop consumes one SQMMA K slice per CTA K tile.
_MXFP8_SQMMA_MN: dict[_TileShape, tuple[int, int]] = {
    (32, 32, 256): (32, 32),
    (32, 192, 128): (32, 64),
    (32, 256, 128): (32, 128),
    (32, 384, 128): (32, 128),
    (64, 96, 256): (64, 32),
    (64, 384, 128): (64, 128),
    (128, 128, 128): (64, 64),
    (128, 128, 256): (128, 64),
    (128, 256, 128): (64, 128),
    (128, 384, 128): (128, 128),
    (256, 256, 128): (128, 128),
    (256, 256, 256): (128, 128),
}


def _select_mxfp8_sqmma_shape(cta: _TileShape) -> _TileShape:
    inst_m, inst_n = _MXFP8_SQMMA_MN[cta]
    return inst_m, inst_n, cta[2]


_MXFP8_STAGES_BY_CTA: dict[_TileShape, int] = {
    (32, 32, 256): 2,
    (32, 192, 128): 2,
    (32, 256, 128): 2,
    (32, 384, 128): 2,
    (64, 96, 256): 3,
    (64, 384, 128): 3,
    (128, 128, 128): 3,
    (128, 128, 256): 3,
    (128, 256, 128): 4,
    (128, 384, 128): 3,
    (256, 256, 128): 4,
    (256, 256, 256): 2,
}


def _select_mxfp8_stages(desc: GemmDesc, cta: _TileShape) -> int:
    if cta == (128, 384, 128) and desc.m == 128:
        return 4
    return _MXFP8_STAGES_BY_CTA[cta]


def _select_mxfp8_tile_schedule(m: int, n: int, k: int) -> str:
    preset = get_mxfp8_preset(m, n, k)
    return preset.tile_schedule if preset is not None else "persistent"


def _select_mxfp8_num_ctas(m: int, n: int, k: int) -> int:
    preset = get_mxfp8_preset(m, n, k)
    return preset.num_ctas if preset is not None else 0


def _select_mxfp8_store(m: int, n: int, k: int) -> Optional[str]:
    preset = get_mxfp8_preset(m, n, k)
    return preset.store if preset is not None else None


def _select_mxfp8_scale_load(m: int, n: int, k: int) -> Mp32ScaleLoadConfig:
    preset = get_mxfp8_preset(m, n, k)
    return preset.scale_load if preset is not None else Mp32ScaleLoadConfig()


def _select_mxfp8_tme_load(m: int, n: int, k: int) -> Mp32TmeLoadConfig:
    preset = get_mxfp8_preset(m, n, k)
    if preset is None or preset.tme_k_tiles_per_group == 1:
        return Mp32TmeLoadConfig()
    return Mp32TmeLoadConfig(k // preset.cta_tile[2], preset.tme_k_tiles_per_group)


def _select_mxfp8_tile_k_partition(m: int, n: int, k: int) -> Mp32TileKPartition:
    preset = get_mxfp8_preset(m, n, k)
    return preset.tile_k_partition if preset is not None else Mp32TileKPartition()


def _select_mxfp8_tme_b_outer_cache_hint(m: int, n: int, k: int) -> str:
    preset = get_mxfp8_preset(m, n, k)
    return preset.tme_b_outer_cache_hint if preset is not None else "normal"


def _tiles(m: int, n: int, tile_m: int, tile_n: int) -> int:
    return _ceil_div(m, tile_m) * _ceil_div(n, tile_n)


def _waves_and_tail(
    m: int, n: int, tile_m: int, tile_n: int, num_mps: int
) -> tuple[int, float]:
    tiles = _tiles(m, n, tile_m, tile_n)
    slots = min(tiles, num_mps)
    waves = _ceil_div(tiles, slots)
    last_wave_tiles = tiles - (waves - 1) * slots
    return waves, last_wave_tiles / num_mps


def _tile_k_values(desc: GemmDesc) -> tuple[int, int]:
    elem_bytes = desc.get_mma_element_bits() // 8
    return 128 // elem_bytes, 256 // elem_bytes


def _finalize_plan(
    desc: GemmDesc,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    instruction_m: Optional[int] = None,
    instruction_n: Optional[int] = None,
    *,
    schedule: Literal["normal", "pingpong"] = "normal",
    stages: Optional[int] = None,
    stage_cap: Optional[int] = None,
    use_tme: bool = True,
    grid_mode: str = "persistent",
    lsu_store_elements: int = 1,
    num_ctas: int = 0,
    scale_load: Mp32ScaleLoadConfig = Mp32ScaleLoadConfig(),
    tme_b_outer_cache_hint: str = "normal",
    tme_load: Mp32TmeLoadConfig = Mp32TmeLoadConfig(),
    tile_k_partition: Mp32TileKPartition = Mp32TileKPartition(),
) -> Optional[GemmConfig]:
    """Apply TME/LSU fallbacks, hardware limits and the runtime grid rule."""
    if desc.n % (4 if desc.dtype_d == "fp32" else 8):
        use_tme = False
        schedule = "normal"

    layout = Layout(
        tile_m,
        tile_n,
        tile_k,
        schedule=schedule,
        use_tme_epilogue=use_tme,
        lsu_store_elements=lsu_store_elements,
        tile_k_partition=tile_k_partition,
        instruction_m=instruction_m,
        instruction_n=instruction_n,
    )
    storage = MP32ArchSpec.get_storage_config(desc, layout)

    if use_tme and desc.dtype_d == "fp32":
        tme_limit = MP32ArchSpec.get_max_stages(layout, storage)
        if tme_limit < 3:
            layout = replace(layout, schedule="normal", use_tme_epilogue=False)
            storage = MP32ArchSpec.get_storage_config(desc, layout)
            lsu_limit = MP32ArchSpec.get_max_stages(layout, storage)
            stages = min(4, lsu_limit)

    limit = MP32ArchSpec.get_max_stages(layout, storage)
    depth = limit if stages is None else stages
    if stage_cap is not None:
        depth = min(depth, stage_cap)
    if not 2 <= depth <= limit:
        return None

    pipeline = MP32ArchSpec.get_pipeline_config(desc, layout, storage, stages=depth)
    if pipeline is None or pipeline.smem_size > MP32ArchSpec._SMEM_CAPACITY:
        return None

    launch = MP32ArchSpec.get_launch_config(desc, layout, grid_mode, num_ctas)
    if launch.num_threads > MP32ArchSpec._MAX_THREADS:
        return None

    return GemmConfig(
        layout, storage, pipeline, launch, scale_load, tme_b_outer_cache_hint, tme_load
    )


def _select_tier1(desc: GemmDesc) -> Optional[GemmConfig]:
    tk_128b, _ = _tile_k_values(desc)
    return _finalize_plan(
        desc,
        256,
        256,
        tk_128b,
    )


def _select_tier2(desc: GemmDesc, num_mps: int) -> Optional[GemmConfig]:
    tk_128b, tk_256b = _tile_k_values(desc)
    if desc.m <= 32:
        if desc.kind == "fp8":
            waves, tail = _waves_and_tail(desc.m, desc.n, 32, 384, num_mps)
            if waves <= 2 and tail >= 0.75:
                return _finalize_plan(desc, 32, 384, 128, stages=2)
            return _finalize_plan(desc, 32, 128, 64, stages=2)
        return _finalize_plan(desc, 32, 64, 64, stages=2)

    schedule: Literal["normal", "pingpong"] = (
        "pingpong"
        if "pingpong" in MP32ArchSpec.supported_schedules(desc.kind)
        else "normal"
    )
    if desc.m <= 64:
        tile_k = tk_256b if desc.k >= tk_256b else tk_128b
        return _finalize_plan(
            desc,
            64,
            64,
            tile_k,
            schedule=schedule,
            stages=2,
        )

    _, tail = _waves_and_tail(desc.m, desc.n, 128, 384, num_mps)
    if tail >= 0.75 and desc.dtype_d != "fp32":
        return _finalize_plan(desc, 128, 384, tk_128b, stages=3)
    return _finalize_plan(
        desc,
        128,
        256,
        tk_128b,
        schedule=schedule,
        stages=4,
    )


def _select_tier3(desc: GemmDesc, num_mps: int) -> Optional[GemmConfig]:
    tk_128b, tk_256b = _tile_k_values(desc)
    if desc.n < 1024:
        tile_k = tk_256b if desc.k >= tk_256b else tk_128b
        return _finalize_plan(desc, 32, 32, tile_k, stages=2)

    if desc.kind in ("bf16", "fp16"):
        tiles = _tiles(desc.m, desc.n, 128, 128)
        if tiles <= num_mps:
            return _finalize_plan(desc, 128, 128, tk_128b, stage_cap=7)
        return _finalize_plan(desc, 128, 128, tk_128b, stages=3)

    tiles_128 = _tiles(desc.m, desc.n, 128, 128)
    if desc.m <= 128 and desc.k >= 8192 and tiles_128 <= num_mps:
        return _finalize_plan(desc, 128, 128, 256, stages=2)
    if desc.m <= 128:
        return _finalize_plan(desc, 128, 64, 128, stages=3)
    return _finalize_plan(desc, 128, 128, 128, stages=3)


def _select_tier4(desc: GemmDesc, num_mps: int) -> Optional[GemmConfig]:
    tk_128b, tk_256b = _tile_k_values(desc)
    if (
        desc.m > 32
        and desc.kind in ("bf16", "fp16")
        and _ceil_div(desc.n, 64) >= num_mps
    ):
        tile_k = tk_256b if desc.k >= tk_256b else tk_128b
        return _finalize_plan(desc, 64, 64, tile_k, stages=3)

    tiles_32 = _tiles(desc.m, desc.n, 32, 32)
    tile_n = (
        64
        if tiles_32 > 4 * num_mps or (desc.m >= 16 and tiles_32 > 3 * num_mps)
        else 32
    )
    tile_k = tk_256b if desc.k >= tk_256b else tk_128b

    if desc.kind == "fp8":
        stages = None if tiles_32 <= num_mps and desc.k >= 16 * tile_k else 2
    else:
        stages = 4 if tiles_32 <= 2 * num_mps else 3
    return _finalize_plan(
        desc,
        32,
        tile_n,
        tile_k,
        stages=stages,
    )


def select_mp32_policy(desc: GemmDesc, num_mps: int) -> Optional[GemmConfig]:
    """Select a calibrated MXFP8 preset or fall back to the full-device tiers."""
    cta = _select_mxfp8_cta_tile(desc, num_mps)
    if cta is not None:
        inst_m, inst_n, _ = _select_mxfp8_sqmma_shape(cta)
        stages = _select_mxfp8_stages(desc, cta)
        shape = (desc.m, desc.n, desc.k)
        store = _select_mxfp8_store(*shape)
        assert store is not None
        plan = _finalize_plan(
            desc,
            *cta,
            inst_m,
            inst_n,
            stages=stages,
            use_tme=store == "Tme",
            grid_mode=_select_mxfp8_tile_schedule(*shape),
            num_ctas=_select_mxfp8_num_ctas(*shape),
            scale_load=_select_mxfp8_scale_load(*shape),
            tme_load=_select_mxfp8_tme_load(*shape),
            tile_k_partition=_select_mxfp8_tile_k_partition(*shape),
            tme_b_outer_cache_hint=_select_mxfp8_tme_b_outer_cache_hint(*shape),
            lsu_store_elements={"LsuBf16x8": 8, "PermuteN": 32}.get(store, 1),
        )
        if plan is not None:
            return plan

    if num_mps <= 0 or desc.physical_num_mps != num_mps:
        return None
    wide_n = desc.n >= 256 * num_mps
    if desc.m >= 512 or (desc.m >= 256 and wide_n):
        return _select_tier1(desc)
    if desc.m < 256 and wide_n:
        return _select_tier2(desc, num_mps)
    if 64 < desc.m < 512:
        return _select_tier3(desc, num_mps)
    if desc.m <= 64:
        return _select_tier4(desc, num_mps)
    return None
